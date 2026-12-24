"""No daemon, GPU, host topology or network required."""
import io
import json
from pathlib import Path
import struct
import unittest
from unittest.mock import MagicMock, patch

import container_broker as cb
from deployment_config import defaults


class BrokerTests(unittest.TestCase):
    def setUp(self):
        def stub(name, **kwargs):
            mock = patch(name, **kwargs)
            self.addCleanup(mock.stop)
            return mock.start()

        self.run = stub("container_broker.subprocess.run", side_effect=AssertionError)
        self.units = {}
        self.created = []
        self.removed = []
        self.docker = stub("container_broker.docker", side_effect=self.fake)
        self.vacant = stub("container_broker.vacant")
        self.idle = stub("container_broker.idle")
        stub("container_broker.render", return_value=("/dev/dri/renderD128", 44, "pci"))
        stub("container_broker.model_dir", return_value=Path("models"))
        self.ready = stub("container_broker.ready", return_value=True)
        stub("os.getuid", create=True, return_value=1000)
        stub("os.getgid", create=True, return_value=1000)
        stub("affinity.topology", return_value=dict(total=2, p=1, e=1,
             cores=[dict(kind="P", cpus=[0, 1]), dict(kind="E", cpus=[3])]))
        stub("affinity.verify", return_value=True)
        self.proc = stub("pathlib.Path.read_text", return_value="Cpus_allowed_list:\t0-1,3\n")
        self.broker = cb.Broker(Path.cwd())

    def fake(self, *args):
        if args[:2] == ("container", "inspect"):
            name = args[-1]
            self.assertIn(name, [u.name for u in cb.UNITS.values()] + [cb.ORIGINAL])
            if name == cb.ORIGINAL and name in self.units:
                return json.dumps(self.units[name])
            return json.dumps([self.units[name]]) if name in self.units else None
        if args[0] == "create":
            self.created.append(args)
            name = args[args.index("--name")+1]
            self.assertNotIn(name, self.units)
            cid = f"{len(self.created):064x}"
            mask = args[args.index("--cpuset-cpus")+1] if "--cpuset-cpus" in args else ""
            label = args[args.index("--label")+1].split("=", 1)
            self.units[name] = dict(Name="/"+name, Id=cid, Config=dict(Labels=dict([label])),
                                    HostConfig=dict(CpusetCpus=mask), State=dict(Status="created"))
            return cid
        name, = [k for k, v in self.units.items() if v["Id"] == args[-1]]
        if args[0] == "start":
            self.units[name]["State"] = dict(Status="running", Pid=23)
        else:
            self.assertEqual(args[:2], ("rm", "-f"))
            self.removed.append(self.units.pop(name)["Id"])

    def call(self, action="start", key="CPU/doc", **kwargs):
        request = dict(action=action, id=key, confirm=True, settings=defaults(key.split("/")[0]))
        return self.broker.request({**request, **kwargs})

    def test_strict_requests(self):
        for data in (dict(confirm=1), dict(command="whoami"), dict(id=cb.ORIGINAL),
                     dict(settings={"mode": "auto", "path": "x"}), dict(id=[])):
            self.assertFalse(self.call(**data)["ok"])
        self.assertFalse(self.call(key="UHD770/doc", settings={"device": 1})["ok"])
        self.assertFalse(self.call(key="B70/llm", settings=dict(defaults("B70"), mtp=True))["ok"])
        self.docker.assert_not_called()

    def test_lifecycle(self):
        self.assertTrue(self.call()["ok"])
        args, = self.created
        self.assertIn(cb.OVMS, args)
        self.assertIn("127.0.0.1:39321:8000", args)
        self.assertIn("--pull=never", args)
        self.assertNotIn("--configure", args)
        self.assertIn("readonly", args[args.index("--mount")+1])
        self.assertNotIn("--device", args)
        self.assertEqual(args[args.index("--cpuset-cpus")+1], "0,1,3")
        items = self.broker.request({"action": "list"})["items"]
        self.assertEqual(len(items), 13)
        self.assertFalse(items["B70/llm"]["enabled"])
        item = items["CPU/doc"]
        self.assertEqual(item["state"], "online")
        self.assertTrue(item["verified"])
        self.assertEqual(item["cpus"], [0, 1, 3])
        self.assertFalse(self.call()["ok"])
        self.assertTrue(self.call("stop")["ok"])
        self.assertEqual(self.removed, [item["instance"]])

    def test_gpu_roles(self):
        for i, role in enumerate(cb.ROLES):
            self.assertTrue(self.call(key="UHD770/"+role)["ok"])
            args = self.created[-1]
            self.assertIn(f"127.0.0.1:{39421+i}:8000", args)
            self.assertNotIn("--cpuset-cpus", args)
            self.assertIn("--device", args)
            if role in ("det", "rec"):
                self.assertIn("GPU", args)
            item = self.broker.status(cb.UNITS["UHD770/"+role])
            self.assertEqual(item["state"], "online")
            self.assertIs(item["verified"], True)

    def test_gpu_replaced_during_probe(self):
        unit = cb.UNITS["UHD770/doc"]
        self.assertTrue(self.call(key="UHD770/doc")["ok"])

        def replace(unit):
            self.units[unit.name]["Id"] = "a"*64
            return True

        self.ready.side_effect = replace
        item = self.broker.status(unit)
        self.assertEqual(item["state"], "fault")
        self.assertFalse(item["verified"])
        self.assertIsNone(item["instance"])

    def test_external_profile_is_exact_and_read_only(self):
        cmd = ["/model", "--served-model-name", cb.LLM, "--max-model-len", "8192",
               "--max-num-seqs", "4", "--language-model-only", "--enforce-eager",
               "--gpu-memory-utilization", "0.88"]
        original = ["/"+cb.ORIGINAL, "running", cb.VLLM, ["vllm", "serve"], cmd,
                    [{"HostIp": "127.0.0.1", "HostPort": "39127"}]]
        self.units[cb.ORIGINAL] = original
        items = self.broker.request({"action": "list"})["items"]
        self.assertEqual(items["external_b70"], dict(settings=defaults("B70"), verified=True))
        for action in ("start", "stop", "apply"):
            self.assertFalse(self.call(action, id="external_b70")["ok"])
        for index, value in enumerate(("/another", "exited", "other", ["wrapper"],
                                       cmd+["--speculative-config", "private"], [])):
            self.units[cb.ORIGINAL] = original.copy()
            self.units[cb.ORIGINAL][index] = value
            self.assertIsNone(cb.external_b70())
        self.units[cb.ORIGINAL] = original
        cmd[-1] = "0.89"
        self.assertNotIn("external_b70", self.broker.request({"action": "list"})["items"])
        self.assertFalse(self.created or self.removed)

    def test_not_adopted_or_replaced(self):
        self.assertTrue(self.call()["ok"])
        info, = self.units.values()
        original = info["Id"]
        info["Id"] = "a"*64
        self.assertFalse(self.call("stop")["ok"])
        info["Id"] = original
        info["Config"]["Labels"][cb.LABEL] = "foreign"
        self.assertFalse(self.call("apply")["ok"])
        self.assertFalse(self.removed)

    def test_binding_mismatch_cleanup(self):
        self.proc.return_value = "Cpus_allowed_list:\t1"
        self.assertFalse(self.call()["ok"])
        self.assertEqual(len(self.removed), 1)
        self.assertFalse(self.units)

    def test_apply_restores_verified_profile(self):
        self.assertTrue(self.call()["ok"])
        result = self.call("apply", settings=dict(mode="total", total=1))
        self.assertFalse(result["ok"])
        self.assertIn("restored", result["error"])
        self.assertEqual(len(self.removed), 2)
        self.assertEqual(self.broker.status(cb.UNITS["CPU/doc"])["settings"], {"mode": "auto"})

    def test_timeout_cleanup(self):
        self.ready.return_value = False
        with patch.object(cb.time, "monotonic", side_effect=[0, 1, 90]), patch.object(cb.time, "sleep"):
            result = self.call()
        self.assertFalse(result["ok"])
        self.assertEqual(len(self.removed), 1)

    def test_b70_guards(self):
        key = "B70/llm"
        self.assertFalse(self.call(key=key)["ok"])
        self.broker.allow_b70 = True
        self.units[cb.ORIGINAL] = dict(Name="/"+cb.ORIGINAL)
        self.assertFalse(self.call(key=key)["ok"])
        self.units.clear()
        self.vacant.side_effect = OSError("private path")
        result = self.call(key=key)
        self.assertFalse(result["ok"])
        self.assertNotIn("private", result["error"])
        self.vacant.assert_called_with(39127)
        self.vacant.side_effect = None
        self.idle.side_effect = PermissionError()
        self.assertFalse(self.call(key=key)["ok"])
        self.assertFalse(self.created)
        self.idle.side_effect = None
        self.assertTrue(self.call(key=key)["ok"])
        self.assertTrue(self.broker.status(cb.UNITS[key])["verified"])
        args, = self.created
        self.assertIn(cb.VLLM, args)
        self.assertIn("127.0.0.1:39327:8000", args)
        self.assertIn("--gpu-memory-utilization", args)
        self.assertNotIn("speculative", " ".join(args))

    def test_peer_and_frame(self):
        with patch.object(cb.socket, "SO_PEERCRED", 17, create=True):
            conn = MagicMock()
            conn.getsockopt.return_value = struct.pack("3i", 1, 1001, 1)
            cb.handle(conn, self.broker)
            conn.makefile.assert_not_called()
            conn.getsockopt.return_value = struct.pack("3i", 1, 1000, 1)
            conn.makefile.return_value = io.BytesIO(b"x"*4097+b"\n")
            cb.handle(conn, self.broker)
            self.assertFalse(json.loads(conn.sendall.call_args.args[0])["ok"])
            self.docker.assert_not_called()


if __name__ == "__main__":
    unittest.main()
