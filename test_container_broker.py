"""No daemon, GPU, host topology or network required."""
import io
import json
from datetime import datetime, timezone
from pathlib import Path
import struct
import threading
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

        stub("container_broker.subprocess.run", side_effect=AssertionError)
        self.containers = {}
        self.created = []
        self.calls = []
        self.fail_create = 0
        self.docker = stub("container_broker.docker", side_effect=self.fake)
        self.vacant = stub("container_broker.vacant")
        stub("container_broker.render", side_effect=lambda device: (
            Path("/dev/dri/renderD129" if device == "B70" else "/dev/dri/renderD128"), 44, None))
        stub("container_broker.renders", side_effect=lambda device: [cb.render(device)])
        stub("container_broker.model_dir", side_effect=lambda root, unit: self.broker.folder(unit))
        self.ready = stub("container_broker.ready", return_value=True)
        stub("os.getuid", create=True, return_value=1000)
        stub("os.getgid", create=True, return_value=1000)
        stub("affinity.topology", return_value=dict(total=2, p=1, e=1,
             cores=[dict(kind="P", cpus=[0, 1]), dict(kind="E", cpus=[3])]))
        stub("affinity.verify", return_value=True)
        stub("pathlib.Path.read_text", return_value="Cpus_allowed_list:\t0-1,3\n")
        self.broker = cb.Broker(Path.cwd())

    def add(self, unit, settings=None, status="running", cid=None):
        """A container as deploy.sh or the broker leaves it."""
        settings = defaults(cb.kind(unit)) if settings is None else settings
        gpu = [] if unit.device == "CPU" else [dict(PathOnHost=str(cb.render(unit.device)[0]))]
        self.containers[unit.name] = dict(
            Name="/"+unit.name, Id=cid or f"{unit.port:064x}",
            Image=cb.VLLM_ID if cb.is_vllm(unit) or cb.is_pooling(unit) else cb.OVMS_ID,
            Config=dict(Cmd=cb.command(unit, settings), Labels={}),
            HostConfig=dict(CpusetCpus="", Devices=gpu,
                            PortBindings={"8000/tcp": [dict(HostIp="127.0.0.1", HostPort=str(unit.port))]}),
            Mounts=[dict(Destination="/model", Source=str(self.broker.folder(unit)), RW=False)],
            State=dict(Status=status, Pid=23, ExitCode=1,
                       StartedAt=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.0Z")))

    def fake(self, *args, **kwargs):
        self.calls.append(args)
        if args[:2] == ("container", "inspect"):
            name = args[-1]
            if "--format" not in args and len(args) > 3:
                return json.dumps([self.containers[n] for n in args[2:]])
            if "--format" in args:
                info = next(c for c in self.containers.values() if c["Id"] == name)
                return info["Name"]+" "+json.dumps(info["HostConfig"]["Devices"])
            return json.dumps([self.containers[name]]) if name in self.containers else None
        if args[0] == "ps" and "-a" in args:
            return "\n".join(self.containers)
        if args[0] == "ps":
            return "\n".join(c["Id"] for c in self.containers.values())
        if args[0] == "create":
            if self.fail_create:
                self.fail_create -= 1
                raise cb.Refused("Local Docker operation failed")
            self.created.append(args)
            name = args[args.index("--name")+1]
            self.assertNotIn(name, self.containers)
            unit = next(u for u in self.broker.units.values() if u.name == name)
            label = args[args.index("--label")+1].split("=", 1)[1]
            self.add(unit, json.loads(label), "created", f"{len(self.created):064x}")
            info = self.containers[name]
            info["Config"]["Labels"] = {cb.LABEL: label}
            if "--cpuset-cpus" in args:
                info["HostConfig"]["CpusetCpus"] = args[args.index("--cpuset-cpus")+1]
            return info["Id"]
        cid = args[-1]
        name, = [k for k, v in self.containers.items() if v["Id"] == cid]
        if args[0] == "start":
            self.containers[name]["State"]["Status"] = "running"
        elif args[0] == "stop":
            self.containers[name]["State"]["Status"] = "exited"
        else:
            self.assertEqual(args[:2], ("rm", "-f"))
            del self.containers[name]

    def call(self, action="start", key="CPU/doc", **kwargs):
        device, role = key.split("/")
        settings = defaults("CARD" if device == "B70" and role != "llm" else device)
        request = dict(action=action, id=key, confirm=True, settings=settings)
        return self.broker.request({**request, **kwargs})

    def test_layout_matches_deploy_script(self):
        self.assertEqual(len(cb.UNITS), 21)
        self.assertEqual(cb.UNITS["B70/doc"].name, "case1-doc-39321")
        self.assertEqual(len({u.port for u in cb.UNITS.values()}), 21)
        self.assertNotIn("B70/doc", cb.units(igpu_llm=True))
        self.assertEqual(cb.UNITS["CPU/doc"].name, "case1-doc-39121")
        self.assertEqual(cb.UNITS["UHD770/rec"].name, "case1-rec-39226")
        self.assertEqual(cb.UNITS["B70/llm"].name, "case1-b70-35-39127")
        test = cb.units("case1test", 1000)
        self.assertEqual(test["CPU/doc"].name, "case1test-doc-40121")
        self.assertFalse({u.name for u in test.values()} & {u.name for u in cb.UNITS.values()})

    def test_strict_requests(self):
        for data in (dict(confirm=1), dict(command="whoami"), dict(id="case1-doc-39121"),
                     dict(settings={"mode": "auto", "path": "x"}), dict(id=[])):
            self.assertFalse(self.call(**data)["ok"])
        self.assertFalse(self.call(key="B70/llm", settings=dict(defaults("B70"), mtp=True))["ok"])
        self.docker.assert_not_called()

    def test_adopts_deploy_sh_containers_and_stops_them(self):
        for unit in self.broker.units.values():
            self.add(unit)
        items = self.broker.request({"action": "list"})["items"]
        self.assertEqual({(v["state"], v["enabled"]) for v in items.values()}, {("online", True)})
        self.assertEqual(items["B70/llm"]["settings"], defaults("B70"))
        self.assertTrue(self.call("stop", "B70/llm")["ok"])
        self.assertNotIn("case1-b70-35-39127", self.containers)
        self.assertEqual(len(self.containers), 20)

    def in_thread(self, **request):
        replies = []
        thread = threading.Thread(target=lambda: replies.append(self.broker.request(request)), daemon=True)
        thread.start()
        return thread, replies

    def hold_probe(self, key):
        """The probe of one unit waits, which keeps a listing under way."""
        entered, release, probes = threading.Event(), threading.Event(), []

        def probe(unit, headers=None):
            probes.append(unit)
            if unit == self.broker.units[key]:
                entered.set()
                release.wait(5)
            return True

        self.ready.side_effect = probe
        return entered, release, probes

    def test_listings_at_the_same_time_share_one_survey(self):
        for unit in self.broker.units.values():
            self.add(unit)
        entered, release, probes = self.hold_probe("B70/llm")
        first, one = self.in_thread(action="list")
        self.assertTrue(entered.wait(5))
        second, two = self.in_thread(action="list")
        second.join(.2)
        release.set()
        for thread in (first, second):
            thread.join(5)
        for reply in (one[0], two[0]):
            self.assertEqual({v["state"] for v in reply["items"].values()}, {"online"})
        self.assertEqual(len(probes), len(self.broker.units))

    def test_a_listing_taken_before_a_change_is_not_shared(self):
        for unit in self.broker.units.values():
            self.add(unit)
        entered, release, _ = self.hold_probe("B70/llm")
        changing, finish = threading.Event(), threading.Event()

        def change(unit, action, settings):
            changing.set()
            finish.wait(5)

        with patch.object(self.broker, "change", side_effect=change):
            first, one = self.in_thread(action="list")
            self.assertTrue(entered.wait(5))
            stop, _ = self.in_thread(action="stop", id="CPU/doc", confirm=True, settings=defaults("CPU"))
            self.assertTrue(changing.wait(5))  # CPU/doc had been looked at already
            second, two = self.in_thread(action="list")
            second.join(.2)
            release.set()
            first.join(5)
            second.join(5)
            finish.set()
            stop.join(5)
        self.assertEqual(one[0]["items"]["CPU/doc"]["state"], "online")
        self.assertEqual(two[0]["items"]["CPU/doc"]["state"], "loading")
        self.assertEqual(two[0]["items"]["CPU/rerank"]["state"], "online")

    def test_small_models_share_the_card_with_the_large_model(self):
        self.assertFalse(self.call(key="B70/doc")["ok"])  # The operator has not allowed the card.
        self.broker.allow_b70 = True
        self.assertTrue(self.call(key="B70/doc")["ok"])
        args, = self.created
        self.assertIn(cb.OVMS_IMAGE, args)
        self.assertIn("/dev/dri/renderD129", args)
        self.assertIn("type=bind,src="+str(self.broker.root/"uhd"/"embedding")+",dst=/model,readonly", args)
        self.assertTrue(self.call(key="B70/llm")["ok"])
        self.add(self.broker.units["B70/rerank"])
        self.containers["case1-b70-35-39127"]["State"]["Status"] = "exited"
        self.assertTrue(self.call(key="B70/llm")["ok"])

    def test_small_model_goes_on_the_card_asked_for(self):
        self.broker.allow_b70 = True
        cards = [(Path(f"/dev/dri/renderD{n}"), 44, None) for n in (129, 130)]
        with patch("container_broker.renders", return_value=cards):
            self.assertTrue(self.call(key="B70/det", settings={"card": 1})["ok"])
            args, = self.created
            self.assertEqual([args[i+1] for i, a in enumerate(args) if a == "--device"], ["/dev/dri/renderD130"])
            info = self.containers[self.broker.units["B70/det"].name]
            info["HostConfig"]["Devices"] = [dict(PathOnHost="/dev/dri/renderD130")]
            self.assertEqual(cb.launch_settings(self.broker.units["B70/det"], info), {"card": 1})
            self.assertTrue(self.broker.matches(self.broker.units["B70/det"], info))
            self.assertFalse(self.call(key="B70/rec", settings={"card": 2})["ok"])
            self.assertFalse(self.call(key="B70/rec", settings={})["ok"])

    def test_large_model_spans_tp_times_dp_cards(self):
        self.broker.allow_b70 = True
        cards = [(Path(f"/dev/dri/renderD{n}"), 44, None) for n in (129, 130)]
        settings = dict(defaults("B70"), tensor_parallel_size=2)
        with patch("container_broker.renders", return_value=cards):
            self.assertTrue(self.call(key="B70/llm", settings=settings)["ok"])
            args, = self.created
            self.assertEqual([args[i+1] for i, a in enumerate(args) if a == "--device"],
                             ["/dev/dri/renderD129", "/dev/dri/renderD130"])
            self.assertEqual(args[args.index("--tensor-parallel-size")+1], "2")
            self.assertNotIn("--data-parallel-size", args)
            self.assertIn("--cap-add=SYS_PTRACE", args)
            self.assertFalse(self.call("apply", "B70/llm",
                                       settings=dict(settings, data_parallel_size=2))["ok"])

    def exited(self, key, devices=None, label=True, status="exited", settings=None):
        """A broker container of `key` as a reboot leaves it, on other device nodes if given."""
        unit = self.broker.units[key]
        self.add(unit, settings, status)
        info = self.containers[unit.name]
        if label:
            info["Config"]["Labels"] = {cb.LABEL: json.dumps(settings or defaults(cb.kind(unit)))}
        if devices is not None:
            info["HostConfig"]["Devices"] = [dict(PathOnHost=path) for path in devices]
        return unit, info

    def seen(self, unit):
        return self.broker.status(unit)

    def assert_foreign(self, unit):
        item = self.seen(unit)
        self.assertEqual((item["foreign"], item["enabled"]), (True, False))
        self.assertIn("不接管", item["reason"])
        key = f"{unit.device}/{unit.role}"
        for action in ("start", "stop", "apply"):
            self.assertFalse(self.call(action, key)["ok"])
        self.assertIn(unit.name, self.containers)
        self.assertFalse(self.created)
        self.assertFalse([c for c in self.calls if c[0] == "rm"])

    def check_replaced(self, key, devices=None, settings=None, status="exited"):
        """It shows as stopped, and a start removes it and creates one with what is asked now."""
        with self.subTest(key=key, devices=devices, settings=settings, status=status):
            self.containers.clear()
            self.created.clear()
            self.calls.clear()
            unit, info = self.exited(key, devices, status=status, settings=settings)
            old = info["Id"] = "e"*64
            item = self.seen(unit)
            self.assertEqual((item["state"], item["enabled"], item["foreign"], item["reason"], item["settings"]),
                             ("stopped", True, False, "", None))
            reply = self.call(key=key, **({"settings": defaults("BLINE")} if key == cb.bline.BROKER else {}))
            self.assertTrue(reply["ok"], reply)
            self.assertIn(("rm", "-f", old), self.calls)
            self.assertEqual(self.containers[unit.name]["State"]["Status"], "running")
            args, = self.created
            self.assertEqual([args[i+1] for i, a in enumerate(args) if a == "--device"],
                             [] if unit.device == "CPU" else [str(cb.render(unit.device)[0])])

    def test_stopped_container_is_started_anew(self):
        self.broker.allow_b70 = True
        for status in cb.EXITED:
            self.check_replaced("CPU/doc", status=status)
        self.check_replaced("CPU/doc", settings=dict(mode="total", total=2))
        self.assertNotIn("--cpuset-cpus", self.created[-1])
        for key in ("B70/llm", "B70/doc"):
            self.check_replaced(key, ["/dev/dri/renderD131"])
        self.check_replaced("B70/llm", settings=dict(defaults("B70"), max_num_seqs=2))

    def test_stopped_container_of_another_definition_is_replaced(self):
        for field, value in (("Image", "other"), ("Cmd", ["other"])):
            self.containers.clear()
            self.created.clear()
            unit, info = self.exited("CPU/doc")
            (info if field == "Image" else info["Config"])[field] = value
            self.assertEqual(self.seen(unit)["state"], "stopped")
            self.assertTrue(self.call()["ok"])
            self.assertEqual(self.seen(unit)["state"], "online")

    def test_stopped_bline_is_started_anew(self):
        self.broker.allow_b70 = True
        unit = cb.Unit("B70", cb.bline.ROLE, cb.bline.PORT, cb.bline.FOLDER, cb.bline.MODEL, "case1-bline-39128")
        self.broker.units[cb.bline.BROKER] = unit
        self.broker.locks[unit] = threading.Lock()
        key = patch("container_broker.bline.ensure_key", return_value=cb.bline.key_file(self.broker.root))
        key.start()
        self.addCleanup(key.stop)
        plain = self.add

        def add(target, settings=None, status="running", cid=None):
            plain(target, settings, status, cid)
            if target == unit:
                info = self.containers[unit.name]
                info["Image"] = cb.bline.IMAGE_ID
                info["Mounts"] = [
                    dict(Destination=cb.bline.MOUNT, Source=str(self.broker.folder(unit)), RW=False),
                    dict(Destination=cb.bline.KEY_MOUNT, Source=str(cb.bline.key_file(self.broker.root)),
                         RW=False)]

        self.add = add
        self.check_replaced(cb.bline.BROKER, ["/dev/dri/renderD131"], defaults("BLINE"))

    def test_other_containers_stay_foreign(self):
        self.broker.allow_b70 = True
        renumbered = ["/dev/dri/renderD131"]
        cases = [dict(key="CPU/doc", label=False),
                 dict(key="CPU/doc", label=False, status="created"),
                 dict(key="B70/doc", devices=renumbered, label=False),
                 *(dict(key="B70/doc", devices=renumbered, status=status)
                   for status in ("running", "paused", "restarting"))]
        for case in cases:
            with self.subTest(**case):
                self.containers.clear()
                self.calls.clear()
                self.assert_foreign(self.exited(**case)[0])

    def test_running_container_that_differs_is_a_fault(self):
        for field, value in (("Image", "other"), ("Cmd", ["other"])):
            with self.subTest(field=field):
                self.containers.clear()
                unit, info = self.exited("CPU/doc", status="running")
                (info if field == "Image" else info["Config"])[field] = value
                self.assertEqual(self.seen(unit)["state"], "fault")
                self.assert_foreign(unit)

    def test_listing_asks_docker_a_fixed_number_of_times(self):
        for unit in self.broker.units.values():
            self.add(unit)
        self.calls.clear()
        items = self.broker.request({"action": "list"})["items"]
        self.assertEqual({v["state"] for v in items.values()}, {"online"})
        self.assertLessEqual(len([c for c in self.calls if c[0] == "ps" or "--format" not in c]), 4)

    def test_foreign_container_is_never_touched(self):
        unit = self.broker.units["CPU/doc"]
        for change in (lambda c: c.update(Image="sha256:other"),
                       lambda c: c["Config"].update(Cmd=c["Config"]["Cmd"]+["--extra"]),
                       lambda c: c["Mounts"][0].update(Source="/elsewhere")):
            self.add(unit)
            change(self.containers[unit.name])
            item = self.broker.status(unit)
            self.assertTrue(item["foreign"])
            self.assertFalse(item["enabled"])
            for action in ("start", "stop", "apply"):
                self.assertFalse(self.call(action)["ok"])
            self.assertIn(unit.name, self.containers)
        self.assertFalse(self.created)

    def test_start_loading_online_and_exited(self):
        self.assertTrue(self.call()["ok"])
        args, = self.created
        self.assertIn(cb.OVMS_IMAGE, args)
        self.assertIn("127.0.0.1:39121:8000", args)
        self.assertNotIn("--cpuset-cpus", args)
        self.assertFalse(self.call()["ok"])
        self.ready.return_value = False
        self.assertEqual(self.broker.status(cb.UNITS["CPU/doc"])["state"], "loading")
        self.ready.return_value = None  # no answer in time, and it has never answered
        self.assertEqual(self.broker.status(cb.UNITS["CPU/doc"])["state"], "loading")
        self.ready.return_value = True
        self.assertEqual(self.broker.status(cb.UNITS["CPU/doc"])["state"], "online")
        self.ready.return_value = None  # the same container, now too busy to answer
        self.assertEqual(self.broker.status(cb.UNITS["CPU/doc"])["state"], "online")
        self.ready.return_value = True
        self.containers["case1-doc-39121"]["State"]["Status"] = "exited"
        item = self.broker.status(cb.UNITS["CPU/doc"])
        self.assertEqual((item["state"], item["enabled"]), ("stopped", True))
        self.assertTrue(self.call()["ok"])

    def test_cpu_affinity_and_apply_rollback(self):
        self.assertTrue(self.call(settings=dict(mode="total", total=2))["ok"])
        self.assertEqual(self.created[-1][self.created[-1].index("--cpuset-cpus")+1], "0,1,3")
        self.assertEqual(self.broker.status(cb.UNITS["CPU/doc"])["settings"], dict(mode="total", total=2))
        self.fail_create = 1
        result = self.call("apply")
        self.assertIn("restored", result["error"])
        self.assertEqual(self.broker.status(cb.UNITS["CPU/doc"])["settings"], dict(mode="total", total=2))

    def test_b70_guards(self):
        key = "B70/llm"
        self.assertFalse(self.call(key=key)["ok"])
        self.broker.allow_b70 = True
        other = cb.units("case1test", 1000)["B70/llm"]
        self.add(other, cid="d"*64)
        self.assertIn("GPU in use", self.call(key=key)["error"])
        self.containers.clear()
        self.assertTrue(self.call(key=key)["ok"])
        args, = self.created
        self.assertIn(cb.VLLM, args)
        self.assertIn("127.0.0.1:39127:8000", args)
        self.assertNotIn("speculative", " ".join(args[args.index(cb.VLLM):]))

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
