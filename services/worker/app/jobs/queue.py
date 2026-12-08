"""Redis list carrying job ids (SS-10). Delivery is at-least-once: a job id may arrive
twice (reaper re-push, retry), and the database claim makes the second one a no-op."""
from typing import Optional

# Same name in services/api/app/jobs.py.
SIMULATION_QUEUE = "jobs:simulation"


class JobQueue:
    def __init__(self, client, name: str = SIMULATION_QUEUE):
        self.client = client
        self.name = name

    def push(self, job_id: str) -> None:
        self.client.lpush(self.name, job_id)

    def pop(self, timeout: float = 5.0) -> Optional[str]:
        from redis.exceptions import TimeoutError as RedisTimeout

        try:
            item = self.client.brpop([self.name], timeout=timeout)
        except RedisTimeout:  # a slow server answer to an idle poll: just poll again
            return None
        if item is None:
            return None
        value = item[1]
        return value.decode() if isinstance(value, bytes) else value
