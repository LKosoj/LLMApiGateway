import asyncio
import unittest
from unittest.mock import AsyncMock, Mock, patch

from tests._async_compat import run_async

from llm_gateway_core.services.openrouter_free_models import (
    CODE_EVAL_STDERR_LIMIT_BYTES,
    _run_code_unit_tests,
)

_MODULE = "llm_gateway_core.services.openrouter_free_models"


def _hanging_process(*, kill_side_effect=None):
    started = asyncio.Event()
    killed = asyncio.Event()

    class HangingStderr:
        async def read(self, size):
            started.set()
            # Like a real pipe: EOF arrives only after the child is killed.
            await killed.wait()
            return b""

    class HangingProcess:
        returncode = None
        stderr = HangingStderr()

    process = HangingProcess()
    process.stdin = Mock()
    process.stdin.drain = AsyncMock()
    def kill():
        killed.set()
        if kill_side_effect is not None:
            raise kill_side_effect

    process.kill = Mock(side_effect=kill)
    process.wait = AsyncMock(return_value=-9)
    return process, started


class CodeEvalSubprocessTests(unittest.TestCase):
    def test_code_eval_reads_utf8_stdin_without_environment(self):
        code = 'def f(nums):\n    s = "привет ё"\n    return len(s)\n'

        passed, stderr = run_async(_run_code_unit_tests(code, "f", [([], 8)]))

        self.assertTrue(passed, stderr)

    def test_code_eval_truncates_large_mismatch_message_in_harness(self):
        code = "def f(nums):\n    return [0] * (10**6)\n"

        passed, stderr = run_async(_run_code_unit_tests(code, "f", [([], 0)]))

        self.assertFalse(passed)
        self.assertIn("AssertionError", stderr)
        self.assertIn("...", stderr)
        self.assertLess(len(stderr), 2000)

    def test_code_eval_timeout_with_flooded_stderr_does_not_hang(self):
        code = "def f(nums):\n    d = {}\n    return d['x' * 40000000]\n"

        async def stalled_communicate(process, request):
            # Stop reading stderr while the child floods it, so the pipe stays full at timeout.
            process.stdin.write(request)
            await process.stdin.drain()
            process.stdin.close()
            await asyncio.sleep(10)

        async def scenario():
            with (
                patch(f"{_MODULE}._communicate_code_eval", stalled_communicate),
                patch(f"{_MODULE}.CODE_EVAL_TIMEOUT_SECONDS", 1.0),
            ):
                return await asyncio.wait_for(_run_code_unit_tests(code, "f", [([], 0)]), 4)

        self.assertEqual(run_async(scenario()), (False, "timeout"))

    def test_code_eval_caps_stderr_read_by_parent(self):
        chunks = [b"x" * (48 * 1024)] * 4 + [b""]

        class FloodingStderr:
            async def read(self, size):
                return chunks.pop(0)

        class FloodingProcess:
            returncode = 1
            stderr = FloodingStderr()

            async def wait(self):
                return 1

        process = FloodingProcess()
        process.stdin = Mock()
        process.stdin.drain = AsyncMock()

        with patch(f"{_MODULE}.asyncio.create_subprocess_exec", AsyncMock(return_value=process)):
            passed, stderr = run_async(_run_code_unit_tests("def f(nums):\n    return 0\n", "f", [([], 0)]))

        self.assertFalse(passed)
        self.assertEqual(stderr, "x" * CODE_EVAL_STDERR_LIMIT_BYTES)
        self.assertEqual(chunks, [])

    def test_code_eval_kills_process_when_cancelled(self):
        process, started = _hanging_process()

        async def scenario():
            with patch(f"{_MODULE}.asyncio.create_subprocess_exec", AsyncMock(return_value=process)):
                task = asyncio.create_task(_run_code_unit_tests("def f(nums):\n    return 0\n", "f", [([], 0)]))
                await started.wait()
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task

        run_async(scenario())

        process.kill.assert_called_once_with()
        process.wait.assert_awaited()

    def test_code_eval_cancel_tolerates_already_exited_process(self):
        process, started = _hanging_process(kill_side_effect=ProcessLookupError)

        async def scenario():
            with patch(f"{_MODULE}.asyncio.create_subprocess_exec", AsyncMock(return_value=process)):
                task = asyncio.create_task(_run_code_unit_tests("def f(nums):\n    return 0\n", "f", [([], 0)]))
                await started.wait()
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task

        run_async(scenario())

        process.kill.assert_called_once_with()
        process.wait.assert_awaited()

    def test_code_eval_timeout_kills_and_reports_timeout(self):
        process, _started = _hanging_process()

        with (
            patch(f"{_MODULE}.asyncio.create_subprocess_exec", AsyncMock(return_value=process)),
            patch(f"{_MODULE}.CODE_EVAL_TIMEOUT_SECONDS", 0.01),
        ):
            result = run_async(_run_code_unit_tests("def f(nums):\n    return 0\n", "f", [([], 0)]))

        self.assertEqual(result, (False, "timeout"))
        process.kill.assert_called_once_with()
        process.wait.assert_awaited()


if __name__ == "__main__":
    unittest.main()
