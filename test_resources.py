from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import resources


class Core:
    available_devices = ["CPU", "GPU.0", "GPU.1", "GPU.2", "NPU"]

    def get_property(self, device, name):
        if name == "DEVICE_TYPE":
            return "Type.INTEGRATED" if device == "GPU.0" else "Type.DISCRETE"
        if name == "GPU_DEVICE_TOTAL_MEM_SIZE":
            return 32656*1048576  # what a B70 reports
        if device == "NPU":
            return "Intel(R) AI Boost"
        return "Intel(R) UHD Graphics 770 (iGPU)" if device == "GPU.0" else "Intel(R) Arc(TM) Pro B70 Graphics (dGPU)"


class ResourceTest(unittest.TestCase):
    def test_names_and_fields(self):
        self.assertEqual(resources.clean("13th Gen Intel(R) Core(TM) i7-13700"), "Core i7-13700")
        self.assertEqual(resources.clean("Intel(R) Core(TM) Ultra X7 358H"), "Core Ultra X7 358H")
        self.assertEqual(resources.clean("Intel(R) Graphics (iGPU)"), "Intel Graphics")
        self.assertEqual(resources.field('NAME="x"\nPRETTY_NAME="Ubuntu 24.04"', "PRETTY_NAME", "="),
                         "Ubuntu 24.04")

    def test_direct_address_is_open_only_beyond_loopback(self):
        with patch.object(resources, "address", return_value="10.0.0.5"):
            self.assertEqual(resources.direct("0.0.0.0", 48860), dict(ip="10.0.0.5", open=True, port=48860))
            self.assertFalse(resources.direct("127.0.0.1", 48860)["open"])

    def test_identical_cards_are_counted_and_integrated_comes_first(self):
        gpus, npu = resources.accelerators(Core())
        self.assertEqual(npu, "AI Boost")
        self.assertEqual(gpus, [dict(name="UHD Graphics 770", integrated=True, memory_gb=None, count=1),
                                dict(name="Arc Pro B70", integrated=False, memory_gb=31.9, count=2)])


class LimitsTest(unittest.TestCase):
    def test_memory_bandwidth_is_width_times_speed_of_every_module(self):
        udev = "".join(f"E: MEMORY_DEVICE_{n}_DATA_WIDTH=64\nE: MEMORY_DEVICE_{n}_CONFIGURED_SPEED_MTS=3200\n"
                       for n in (0, 1))
        self.assertEqual(resources.dram_gbs(udev), 51.2)
        self.assertIsNone(resources.dram_gbs(""))

    def test_clocks_and_bandwidth_of_cards_and_npu(self):
        with tempfile.TemporaryDirectory() as tmp:
            sys = Path(tmp)
            for card, pci, ident, name in (("card0", "0000:00:02.0", "0xa780", "gt_max_freq_mhz"),
                                           ("card1", "0000:03:00.0", "0xe223", "device/tile0/gt0/freq0/max_freq")):
                device = sys/"devices"/pci
                device.mkdir(parents=True)
                (device/"device").write_text(ident+"\n")
                (sys/"class"/"drm"/card).mkdir(parents=True)
                (sys/"class"/"drm"/card/"device").symlink_to(device)
                clock = sys/"class"/"drm"/card/name
                clock.parent.mkdir(parents=True, exist_ok=True)
                clock.write_text("1600\n" if ident == "0xa780" else "2800\n")
            with patch.object(resources.monitor, "topology", return_value=[]):
                found = resources.limits(sys, "")
        self.assertEqual(found, dict(igpu_mhz=1600, dgpu_mhz=2800, dgpu_gb=32, dgpu_gbs=608))


if __name__ == "__main__":
    unittest.main()
