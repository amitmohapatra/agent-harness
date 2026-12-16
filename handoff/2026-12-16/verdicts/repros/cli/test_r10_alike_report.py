"""Model-free repro: an alike schedule updated on Confirm drops the model's report mode."""
from tests.integration.test_schedules import WATCH, asked, local, picked_value, planned, seeded
from trellis import Harness, Settings
from trellis.harness.schedules import CONFIRM, REPORT


async def test_alike_update_keeps_report() -> None:
    async with Harness(config=Settings()) as h:
        [had] = await seeded(h, "desk", WATCH)
        again = {**WATCH, "report": "every_time", "alike": had}
        agent = await planned(h, ("schedule_task", again))
        answer = await picked_value(agent, await asked(agent), CONFIRM)
        [s] = list(local(h)._schedules.values())
        print("ANSWER:", answer)
        print("REPORT AFTER UPDATE:", s.metadata.get(REPORT))
        assert s.metadata.get(REPORT) == "every_time"
