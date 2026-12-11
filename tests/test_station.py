import json
import os
import unittest
from pathlib import Path

from inspection.data import render, split_for
from inspection.models import route
from inspection.station import Models, Station, create_app


class StationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(os.environ.get("STATION_ARTIFACTS", "../runtime/artifacts"))
        cls.models = Models(cls.root)

    def setUp(self):
        self.station = Station(self.models)
        self.client = create_app(self.station).test_client()

    def inspect(self, scenario):
        return self.client.post("/inspect", data={"scenario": scenario}).get_json()

    def command(self, text):
        return self.client.post("/command", data={"text": text}).get_json()

    def test_camera_frames_have_repeatable_labels(self):
        frame, condition = render(10, 0, 1)
        other, again = render(10, 0, 1)
        self.assertEqual(condition, again)
        self.assertTrue((frame == other).all())
        self.assertEqual(split_for(10), "test")
        self.assertEqual(split_for(11), "validation")
        self.assertEqual(split_for(12), "train")

    def test_routes(self):
        self.assertEqual(route(0, .9, .8), "accept")
        self.assertEqual(route(1, .9, .8), "reject")
        self.assertEqual(route(2, .7, .8), "review")
        self.assertEqual(route(0, float("nan"), .8), "review")

    def test_camera_to_route_and_log(self):
        accepted = self.inspect("complete")
        self.assertEqual(accepted["last"]["route"], "accept")
        self.assertIsNotNone(accepted["frame"])
        rejected = self.inspect("missing clip")
        self.assertEqual(rejected["last"]["route"], "reject")
        self.assertEqual([event["event"] for event in rejected["events"][:2]], ["decision", "capture"])
        shifted = self.inspect("shifted cap")
        self.assertEqual(shifted["last"]["route"], "reject")
        fault = self.inspect("camera fault")
        self.assertEqual(fault["last"]["route"], "review")
        self.assertIsNone(fault["frame"])

    def test_operator_flow(self):
        self.assertTrue(self.command("jeda mesin")["paused"])
        self.assertIsNone(self.inspect("complete")["last"])
        self.assertTrue(self.command("jeda atau lanjutkan?")["paused"])
        self.assertTrue(self.command("jangan lanjutkan")["paused"])
        self.assertFalse(self.command("lanjutkan mesin")["paused"])
        self.inspect("complete")
        reply = self.command("ambil foto ulang")
        self.assertEqual(reply["events"][1]["event"], "capture")
        self.assertEqual(reply["events"][2]["detail"], "retry")

    def test_ui_and_validation(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"Tray Inspection Station", page.data)
        with self.client.get("/static/station.js") as script:
            self.assertEqual(script.status_code, 200)
        self.assertEqual(self.client.post("/inspect", data={"scenario": "invalid"}).status_code, 400)
        self.assertEqual(self.client.post("/command", data={"text": ""}).status_code, 400)
        state = self.client.get("/state").get_json()
        self.assertFalse(state["paused"])
        self.assertEqual(state["events"], [])

    def test_report_split_sizes(self):
        report = json.loads((self.root / "results.json").read_text())
        self.assertEqual(report["vision"]["splits"]["test"], {"n": 144, "groups": 6})
        self.assertEqual(report["intent"]["n"], 20)


if __name__ == "__main__":
    unittest.main()
