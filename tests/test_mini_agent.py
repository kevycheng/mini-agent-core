"""Mock unit & integration tests for mini-agent (no real LLM API calls)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from compaction import (
    TOOL_PLACEHOLDER_PREFIX,
    compact_messages,
    compact_stage1_prune_tools,
    estimate_chars,
)
import mini_agent
from mini_agent import LiveSpinner, expand_user_command, run_once
from profiles import (
    discover_profiles,
    load_active_agent_name,
    resolve_profile,
)
from resources import (
    discover_prompt_templates,
    discover_skills,
    format_skills_for_system_prompt,
)
from sessions import (
    get_latest_session_id,
    list_sessions,
    load_session,
    save_session,
)
from tools import (
    execute_tool,
    get_tools_schema,
    tool_bash,
    tool_edit,
    tool_read,
    tool_write,
)


def _make_mock_response(
    content: str = "",
    tool_calls: list[dict] | None = None,
) -> SimpleNamespace:
    """Build an OpenAI-like chat completion response object."""
    parsed_calls = None
    if tool_calls:
        parsed_calls = [
            SimpleNamespace(
                id=tc["id"],
                type="function",
                function=SimpleNamespace(
                    name=tc["name"],
                    arguments=json.dumps(tc["arguments"]),
                ),
            )
            for tc in tool_calls
        ]
    message = SimpleNamespace(content=content, tool_calls=parsed_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class TestCoreTools(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_write_and_read_pagination(self) -> None:
        target = self.root / "nested" / "sample.txt"
        lines = [f"line-{i}" for i in range(1, 11)]
        write_res = tool_write(str(target), "\n".join(lines))
        self.assertIn("Successfully wrote", write_res)
        self.assertTrue(target.exists())

        page1 = tool_read(str(target), offset=2, limit=3)
        self.assertIn("2: line-2", page1)
        self.assertIn("4: line-4", page1)
        self.assertNotIn("5: line-5", page1)
        self.assertIn("Use offset=5", page1)

        out_of_range = tool_read(str(target), offset=99, limit=5)
        self.assertIn("Error: offset 99 exceeds", out_of_range)

    def test_edit_unique_missing_and_duplicate(self) -> None:
        target = self.root / "code.py"
        tool_write(str(target), "alpha = 1\nbeta = 2\nalpha = 1\n")

        # Duplicate match -> error
        dup_err = tool_edit(str(target), "alpha = 1", "alpha = 9")
        self.assertIn("matched 2 times", dup_err)

        # Missing match -> error
        miss_err = tool_edit(str(target), "gamma = 3", "gamma = 4")
        self.assertIn("not found", miss_err)

        # Unique match -> success
        ok = tool_edit(str(target), "beta = 2", "beta = 42")
        self.assertIn("Successfully edited", ok)
        self.assertIn("beta = 42", target.read_text(encoding="utf-8"))

    def test_bash_normal_truncation_and_timeout(self) -> None:
        # Normal execution
        ok = tool_bash(f'"{sys.executable}" -c "print(\'hello-agent\')"')
        self.assertIn("[exit_code=0]", ok)
        self.assertIn("hello-agent", ok)

        # Head/tail truncation at 8,000 chars
        long_out = tool_bash(
            f'"{sys.executable}" -c "print(\'A\' * 6000 + \'B\' * 6000)"'
        )
        self.assertLessEqual(len(long_out), 8_000)
        self.assertIn("truncated", long_out)
        self.assertTrue(long_out.endswith("BBBB"))

        # Timeout enforcement (use short 1s timeout in test)
        timed_out = tool_bash(
            f'"{sys.executable}" -c "import time; time.sleep(5)"',
            timeout=1,
        )
        self.assertIn("timed out after 1 seconds", timed_out)

    def test_execute_tool_dispatch_errors(self) -> None:
        self.assertIn("Unknown tool", execute_tool("nonexistent", {}))
        self.assertIn("Invalid JSON", execute_tool("read", "{bad json"))


class TestCompaction(unittest.TestCase):
    def test_stage1_prunes_old_tool_outputs_keeps_recent_10(self) -> None:
        messages: list[dict] = [{"role": "system", "content": "sys"}]
        # Add 12 messages: 2 old (assistant + tool with huge output) + 10 recent
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_old",
                        "type": "function",
                        "function": {"name": "read", "arguments": "{}"},
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": "call_old",
                "content": "X" * 5_000,
            }
        )
        for i in range(10):
            messages.append({"role": "user", "content": f"recent-{i}"})

        compacted = compact_stage1_prune_tools(messages, keep_recent=10)
        self.assertEqual(len(compacted), len(messages))
        self.assertTrue(compacted[2]["content"].startswith(TOOL_PLACEHOLDER_PREFIX))
        self.assertEqual(compacted[-1]["content"], "recent-9")

        # compact_messages must NOT wipe tool outputs when total chars are well under max_chars
        untouched = compact_messages(messages, keep_recent=10, max_chars=160_000)
        self.assertEqual(untouched[2]["content"], "X" * 5_000)

    def test_stage2_summarizes_when_over_40000_chars(self) -> None:
        messages: list[dict] = [{"role": "system", "content": "sys"}]
        # Older user messages totaling > 40,000 chars even after Stage 1
        for i in range(5):
            messages.append({"role": "user", "content": f"old-{i}-" + ("Z" * 10_000)})
        for i in range(10):
            messages.append({"role": "user", "content": f"recent-{i}"})

        self.assertGreater(estimate_chars(messages), 40_000)

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _make_mock_response(
            content="Condensed summary of old work."
        )

        compacted = compact_messages(
            messages,
            client=mock_client,
            model="mock-model",
            keep_recent=10,
            max_chars=40_000,
        )
        mock_client.chat.completions.create.assert_called_once()
        # system + <previous_summary> + 10 recent = 12 messages
        self.assertEqual(len(compacted), 12)
        self.assertEqual(compacted[0]["role"], "system")
        self.assertIn("<previous_summary>", compacted[1]["content"])
        self.assertIn("Condensed summary of old work.", compacted[1]["content"])
        self.assertEqual(compacted[-1]["content"], "recent-9")


class TestAgentLoop(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_run_once_end_to_end_tool_calls(self) -> None:
        target = self.root / "demo.txt"
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = [
            # Step 1: write a file
            _make_mock_response(
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "write",
                        "arguments": {
                            "path": str(target),
                            "content": "hello world\n",
                        },
                    }
                ]
            ),
            # Step 2: edit the file
            _make_mock_response(
                tool_calls=[
                    {
                        "id": "call_2",
                        "name": "edit",
                        "arguments": {
                            "path": str(target),
                            "old_text": "world",
                            "new_text": "mini-agent",
                        },
                    }
                ]
            ),
            # Step 3: read back to verify
            _make_mock_response(
                tool_calls=[
                    {
                        "id": "call_3",
                        "name": "read",
                        "arguments": {"path": str(target)},
                    }
                ]
            ),
            # Step 4: final answer
            _make_mock_response(content="Done! Updated demo.txt to 'hello mini-agent'."),
        ]

        reply = run_once(
            "Create and update demo.txt",
            client=mock_client,
            model="mock-model",
            max_steps=15,
            workspace_root=self.root,
        )
        self.assertIn("hello mini-agent", reply)
        self.assertEqual(target.read_text(encoding="utf-8"), "hello mini-agent\n")
        self.assertEqual(mock_client.chat.completions.create.call_count, 4)

    def test_max_steps_loop_guard(self) -> None:
        mock_client = MagicMock()
        # Model keeps calling read forever
        mock_client.chat.completions.create.return_value = _make_mock_response(
            tool_calls=[
                {
                    "id": "call_loop",
                    "name": "read",
                    "arguments": {"path": str(self.root / "missing.txt")},
                }
            ]
        )

        reply = run_once(
            "Loop forever",
            client=mock_client,
            model="mock-model",
            max_steps=3,
        )
        self.assertIn("reached max_steps=3", reply)
        self.assertEqual(mock_client.chat.completions.create.call_count, 3)

    def test_fallback_model_when_primary_fails(self) -> None:
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = [
            RuntimeError("primary rate limited"),
            _make_mock_response(content="Answered by fallback model."),
        ]

        reply = run_once(
            "Hello",
            client=mock_client,
            model="muse-ember-1.1",
            fallback_model="hy4-flash",
            max_steps=5,
        )
        self.assertEqual(reply, "Answered by fallback model.")
        self.assertEqual(mock_client.chat.completions.create.call_count, 2)
        first_call_model = mock_client.chat.completions.create.call_args_list[0].kwargs["model"]
        second_call_model = mock_client.chat.completions.create.call_args_list[1].kwargs["model"]
        self.assertEqual(first_call_model, "muse-ember-1.1")
        self.assertEqual(second_call_model, "hy4-flash")

    def test_streaming_text_and_tool_calls(self) -> None:
        target = self.root / "streamed.txt"

        def _chunk(content=None, reasoning=None, tool_calls=None):
            delta = SimpleNamespace(
                content=content,
                reasoning_content=reasoning,
                tool_calls=tool_calls,
            )
            return SimpleNamespace(choices=[SimpleNamespace(delta=delta)])

        args_json = json.dumps({"path": str(target), "content": "stream ok"})
        split_at = len(args_json) // 2

        stream_step_1 = iter(
            [
                _chunk(reasoning="planning write..."),
                _chunk(
                    tool_calls=[
                        SimpleNamespace(
                            index=0,
                            id="call_s1",
                            type="function",
                            function=SimpleNamespace(
                                name="write",
                                arguments=args_json[:split_at],
                            ),
                        )
                    ]
                ),
                _chunk(
                    tool_calls=[
                        SimpleNamespace(
                            index=0,
                            id=None,
                            type=None,
                            function=SimpleNamespace(
                                name="",
                                arguments=args_json[split_at:],
                            ),
                        )
                    ]
                ),
            ]
        )
        stream_step_2 = iter(
            [
                _chunk(content="Streamed "),
                _chunk(content="reply done!"),
            ]
        )

        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = [
            stream_step_1,
            stream_step_2,
        ]

        reply = run_once(
            "Write streamed.txt",
            client=mock_client,
            model="muse-ember-1.1",
            stream=True,
            verbose=False,
            workspace_root=self.root,
        )
        self.assertEqual(reply, "Streamed reply done!")
        self.assertEqual(target.read_text(encoding="utf-8"), "stream ok")


class TestSessionPersistence(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.sessions_dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_save_load_prefix_and_list_sessions(self) -> None:
        msgs_a = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "first session prompt"},
            {"role": "assistant", "content": "first reply"},
        ]
        msgs_b = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "second session prompt"},
            {"role": "assistant", "content": "second reply"},
        ]

        save_session("ses_aaaa1111", msgs_a, model="m1", sessions_dir=self.sessions_dir)
        save_session("ses_bbbb2222", msgs_b, model="m2", sessions_dir=self.sessions_dir)

        sid, loaded, meta = load_session("ses_aaaa", sessions_dir=self.sessions_dir)
        self.assertEqual(sid, "ses_aaaa1111")
        self.assertEqual(loaded, msgs_a)
        self.assertEqual(meta["model"], "m1")

        listed = list_sessions(sessions_dir=self.sessions_dir)
        self.assertEqual(len(listed), 2)
        self.assertIn(get_latest_session_id(self.sessions_dir), {"ses_aaaa1111", "ses_bbbb2222"})

    def test_live_spinner_lifecycle(self) -> None:
        spinner = LiveSpinner("working...", enabled=False).start()
        spinner.update("still working...")
        elapsed = spinner.stop()
        self.assertGreaterEqual(elapsed, 0.0)


class TestResources(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_discover_skills_lazy_and_explicit_expand(self) -> None:
        global_skills = self.root / "global_skills" / "demo-skill"
        global_skills.mkdir(parents=True)
        (global_skills / "SKILL.md").write_text(
            "---\nname: demo-skill\ndescription: Demo global skill\n---\nStep 1: Say hi.\n",
            encoding="utf-8",
        )

        skills = discover_skills(
            local_dir=self.root / "local_skills",
            global_dirs=[self.root / "global_skills"],
            extra_dirs=[],
        )
        self.assertEqual(len(skills), 1)
        self.assertEqual(skills[0].name, "demo-skill")
        self.assertEqual(skills[0].description, "Demo global skill")

        # Lazy system prompt only contains name/description/path, not full body
        sys_snippet = format_skills_for_system_prompt(skills)
        self.assertIn("demo-skill", sys_snippet)
        self.assertNotIn("Step 1: Say hi.", sys_snippet)

        # Explicit /skill:<name> loads full body
        expanded, notice = expand_user_command(
            "/skill:demo-skill run now",
            {s.name: s for s in skills},
            {},
        )
        self.assertIn("Step 1: Say hi.", expanded)
        self.assertIn("run now", expanded)
        self.assertIn("demo-skill", notice or "")

    def test_discover_and_expand_prompt_templates(self) -> None:
        prompts_dir = self.root / "prompts"
        prompts_dir.mkdir(parents=True)
        (prompts_dir / "review.md").write_text(
            "---\ndescription: Code review helper\n---\nReview target: {{input}}\n",
            encoding="utf-8",
        )

        templates = discover_prompt_templates(
            local_dir=prompts_dir,
            global_dir=self.root / "no_global",
        )
        self.assertIn("review", templates)
        self.assertEqual(templates["review"].description, "Code review helper")

        expanded, notice = expand_user_command("/review tools.py", {}, templates)
        self.assertEqual(expanded, "Review target: tools.py")
        self.assertIn("/review", notice or "")


class TestAgentProfiles(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.agents_dir = self.root / "agents"
        self.sessions_dir = self.root / "sessions"
        self.agents_dir.mkdir()
        (self.agents_dir / "reviewer.json").write_text(
            json.dumps(
                {
                    "name": "reviewer",
                    "description": "Read-only reviewer",
                    "model": "review-model",
                    "allowed_tools": ["read"],
                    "system_prompt": "Only review code.",
                }
            ),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_sticky_active_agent_and_default_fallback(self) -> None:
        # Initially defaults to "default"
        p0 = resolve_profile(
            None,
            agents_dir=self.agents_dir,
            sessions_dir=self.sessions_dir,
        )
        self.assertEqual(p0.name, "default")

        # Switching explicitly persists "reviewer"
        p1 = resolve_profile(
            "reviewer",
            agents_dir=self.agents_dir,
            sessions_dir=self.sessions_dir,
            persist_if_requested=True,
        )
        self.assertEqual(p1.name, "reviewer")
        self.assertEqual(load_active_agent_name(self.sessions_dir), "reviewer")

        # Next launch with None continues with "reviewer"
        p2 = resolve_profile(
            None,
            agents_dir=self.agents_dir,
            sessions_dir=self.sessions_dir,
        )
        self.assertEqual(p2.name, "reviewer")
        self.assertEqual(p2.sessions_dir(self.sessions_dir), self.sessions_dir / "reviewer")

        # Discover includes both default and reviewer
        profs = discover_profiles(self.agents_dir)
        self.assertIn("default", profs)
        self.assertIn("reviewer", profs)

    def test_allowed_tools_enforcement(self) -> None:
        schema = get_tools_schema(["read"])
        self.assertEqual([s["function"]["name"] for s in schema], ["read"])

        blocked = execute_tool(
            "write",
            {"path": str(self.root / "x.txt"), "content": "nope"},
            allowed_tools=["read"],
        )
        self.assertIn("not allowed", blocked)


class TestImageSupport(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_read_image_attaches_multimodal_user_message(self) -> None:
        from tools import extract_image_attachment, tool_read

        img_path = self.root / "sample.png"
        # Minimal 1x1 PNG header bytes for test
        img_path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)

        res = tool_read(str(img_path))
        self.assertTrue(res.startswith("[Image: "))
        self.assertIn("image/png", res)

        attachment = extract_image_attachment("read", {"path": str(img_path)}, res)
        self.assertIsNotNone(attachment)
        assert attachment is not None
        self.assertEqual(attachment["role"], "user")
        self.assertEqual(attachment["content"][1]["type"], "image_url")
        self.assertTrue(
            attachment["content"][1]["image_url"]["url"].startswith(
                "data:image/png;base64,"
            )
        )

    def test_compaction_prunes_old_image_attachments(self) -> None:
        from compaction import IMAGE_PLACEHOLDER_PREFIX, compact_stage1_prune_tools

        msgs: list[dict] = [{"role": "system", "content": "sys"}]
        # Add an old multimodal image message followed by 12 newer text messages
        msgs.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "[Image loaded via read('a.jpg')]"},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + "A" * 5000}},
                ],
            }
        )
        for i in range(12):
            msgs.append({"role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i}"})

        pruned = compact_stage1_prune_tools(msgs, keep_recent=10)
        self.assertIsInstance(pruned[1]["content"], str)
        self.assertTrue(pruned[1]["content"].startswith(IMAGE_PLACEHOLDER_PREFIX))


class TestBashGuardrailsAndTimeout(unittest.TestCase):
    def test_bash_blocked_command_patterns_guardrail(self) -> None:
        res = execute_tool(
            "bash",
            {"command": "git push origin main"},
            blocked_command_patterns=[r"\bgit\s+push\b", r"\bgit\s+commit\b"],
        )
        self.assertIn("blocked by agent safety guardrail", res)

    def test_bash_profile_default_timeout_and_override(self) -> None:
        # Profile default timeout = 1s should terminate a 5s sleep
        res = execute_tool(
            "bash",
            {"command": f'"{sys.executable}" -c "import time; time.sleep(5)"'},
            default_bash_timeout=1,
        )
        self.assertIn("timed out after 1 seconds", res)

        # Schema exposes optional timeout parameter
        bash_schema = [s for s in get_tools_schema(["bash"]) if s["function"]["name"] == "bash"][0]
        self.assertIn("timeout", bash_schema["function"]["parameters"]["properties"])

    def test_decode_process_output_utf8_and_cp932_fallback(self) -> None:
        from tools import decode_process_output

        utf8_bytes = "限界!お兄ちゃん UTF-8".encode("utf-8")
        self.assertEqual(decode_process_output(utf8_bytes), "限界!お兄ちゃん UTF-8")

        # Verify invalid UTF-8 bytes fall back cleanly without raising
        non_utf8 = "限界!お兄ちゃん".encode("cp932")
        decoded = decode_process_output(non_utf8)
        self.assertTrue(len(decoded) > 0)


    def test_max_context_chars_env_and_profile_override(self) -> None:
        import os
        from compaction import DEFAULT_MAX_CHARS, get_default_max_chars

        old_env = os.environ.get("LLM_MAX_CONTEXT_CHARS")
        try:
            os.environ.pop("LLM_MAX_CONTEXT_CHARS", None)
            self.assertEqual(get_default_max_chars(), DEFAULT_MAX_CHARS)

            os.environ["LLM_MAX_CONTEXT_CHARS"] = "48000"
            self.assertEqual(get_default_max_chars(), 48_000)

            # Profile override takes precedence over env
            self.assertEqual(get_default_max_chars(200_000), 200_000)

            # Invalid env falls back safely
            os.environ["LLM_MAX_CONTEXT_CHARS"] = "not-a-number"
            self.assertEqual(get_default_max_chars(), DEFAULT_MAX_CHARS)
        finally:
            if old_env is None:
                os.environ.pop("LLM_MAX_CONTEXT_CHARS", None)
            else:
                os.environ["LLM_MAX_CONTEXT_CHARS"] = old_env

    def test_estimate_chars_uses_fixed_budget_for_base64_images(self) -> None:
        from compaction import IMAGE_ESTIMATED_CHARS

        huge_b64 = "A" * 200_000
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "check screenshot"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{huge_b64}"},
                    },
                ],
            }
        ]
        estimated = estimate_chars(msgs)
        self.assertEqual(estimated, len("check screenshot") + IMAGE_ESTIMATED_CHARS)
        self.assertLess(estimated, 10_000)

    def test_stage2_compaction_fallback_and_graceful_failure(self) -> None:
        messages: list[dict] = [{"role": "system", "content": "sys"}]
        for i in range(5):
            messages.append({"role": "user", "content": f"old-{i}-" + ("Z" * 10_000)})
        for i in range(10):
            messages.append({"role": "user", "content": f"recent-{i}"})

        # Primary fails, fallback succeeds
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = [
            RuntimeError("primary error"),
            _make_mock_response(content="Fallback summary ok."),
        ]
        compacted = compact_messages(
            messages,
            client=mock_client,
            model="muse-ember-1.1",
            fallback_model="hy4-flash",
            keep_recent=10,
            max_chars=40_000,
        )
        self.assertIn("Fallback summary ok.", compacted[1]["content"])

        # Both fail -> degrades gracefully without raising
        failing_client = MagicMock()
        failing_client.chat.completions.create.side_effect = RuntimeError("all down")
        degraded = compact_messages(
            messages,
            client=failing_client,
            model="muse-ember-1.1",
            fallback_model="hy4-flash",
            keep_recent=10,
            max_chars=40_000,
        )
        self.assertEqual(len(degraded), len(messages))



    def test_mid_run_steering_injects_message_and_can_stop(self) -> None:
        from mini_agent import run_agent_turn

        tc1 = {
            "id": "call_steer_1",
            "name": "read",
            "arguments": {"path": "nonexistent_for_steer_test.txt"},
        }
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = [
            _make_mock_response(content="", tool_calls=[tc1]),
            _make_mock_response(content="Steered reply ok."),
        ]

        steered_once = iter(["改看另一份檔案"])
        reply, msgs, _ = run_agent_turn(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}],
            client=mock_client,
            model="mock-model",
            verbose=False,
            steering_checker=lambda: next(steered_once, None),
        )
        self.assertEqual(reply, "Steered reply ok.")
        self.assertTrue(
            any(
                m.get("role") == "user" and "改看另一份檔案" in str(m.get("content", ""))
                for m in msgs
            )
        )

        # /stop halts the turn gracefully
        mock_client2 = MagicMock()
        mock_client2.chat.completions.create.side_effect = [
            _make_mock_response(content="", tool_calls=[tc1]),
        ]
        stop_reply, _, _ = run_agent_turn(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}],
            client=mock_client2,
            model="mock-model",
            verbose=False,
            steering_checker=lambda: "/stop",
        )
        self.assertIn("Stopped by user steering", stop_reply)

    def test_ask_user_tool_contract(self) -> None:
        # Non-interactive ask_user returns graceful error
        err = execute_tool("ask_user", {"question": "Pick one", "options": ["A", "B"]})
        self.assertIn("unavailable in non-interactive mode", err)

        # Interactive ask_user returns selected option
        ok = execute_tool(
            "ask_user",
            {"question": "Pick one", "options": ["Option A", "Option B"]},
            ask_user_callback=lambda q, opts: opts[1],
        )
        self.assertEqual(ok, "User selected: Option B")

        # Schema includes ask_user only when include_ask_user=True
        names_off = [s["function"]["name"] for s in get_tools_schema(["read"])]
        names_on = [
            s["function"]["name"]
            for s in get_tools_schema(["read"], include_ask_user=True)
        ]
        self.assertEqual(names_off, ["read"])
        self.assertEqual(names_on, ["read", "ask_user"])

    def test_glob_and_grep_skip_build_dirs_and_support_single_file(self) -> None:
        from tools import tool_glob, tool_grep

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src").mkdir()
            (root / "Release").mkdir()
            (root / ".git").mkdir()

            cpp = root / "src" / "HookAPI.cpp"
            cpp.write_text(
                "void Foo() {}\nHRESULT CUbi_CoCreateInstance(REFIID riid) { return S_OK; }\n",
                encoding="utf-8",
            )
            (root / "src" / "HookAPI.h").write_text("#pragma once\n", encoding="utf-8")
            (root / "Release" / "HookAPI.cpp").write_text("CUbi_CoCreateInstance build copy\n", encoding="utf-8")
            (root / ".git" / "HookAPI.cpp").write_text("CUbi_CoCreateInstance git copy\n", encoding="utf-8")

            glob_res = tool_glob("*.cpp", str(root))
            self.assertIn("HookAPI.cpp", glob_res)
            self.assertNotIn("Release", glob_res)
            self.assertNotIn(".git", glob_res)

            grep_dir = tool_grep("CUbi_CoCreateInstance", str(root), glob_filter="*.cpp")
            self.assertIn(":2:", grep_dir)
            self.assertNotIn("Release", grep_dir)

            grep_file = tool_grep("cobi|CUbi_CoCreateInstance", str(cpp), ignore_case=True)
            self.assertIn(":2:", grep_file)

            # Root-level **/src/*.cpp should match src/HookAPI.cpp
            glob_nested = tool_glob("**/src/*.cpp", str(root))
            self.assertIn("HookAPI.cpp", glob_nested)

            # Early truncation when max_results is reached
            many = root / "src" / "many.txt"
            many.write_text("\n".join(f"hit-{i}" for i in range(10)), encoding="utf-8")
            grep_capped = tool_grep("hit-", str(many), max_results=2)
            self.assertIn("2+ match(es)", grep_capped)
            self.assertIn("truncated at 2 matches", grep_capped)

    def test_build_system_prompt_auto_loads_agents_md_from_parent(self) -> None:
        from mini_agent import build_system_prompt

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            child = root / "runtime"
            child.mkdir()
            (root / "AGENTS.md").write_text(
                "Always run mvn -f pom-platform.xml process-resources first.",
                encoding="utf-8",
            )
            prompt = build_system_prompt(skills=[], workspace_dir=child)
            self.assertIn("<workspace_instructions", prompt)
            self.assertIn("pom-platform.xml", prompt)

    def test_env_config_helpers_save_and_detect_api_key(self) -> None:
        import os
        from unittest.mock import patch
        from mini_agent import has_usable_api_key, save_env_config

        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            with patch.dict(
                os.environ,
                {"LLM_API_KEY": "", "LLM_BASE_URL": "", "LLM_MODEL": ""},
                clear=False,
            ):
                self.assertFalse(has_usable_api_key())
                save_env_config(
                    env_file,
                    api_key="test-secret-key-123",
                    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                    model="gemini-2.5-flash",
                )
                self.assertTrue(has_usable_api_key())
                saved = env_file.read_text(encoding="utf-8")
                self.assertIn("LLM_API_KEY=test-secret-key-123", saved)
                self.assertIn("generativelanguage.googleapis.com", saved)




    def test_sensitive_file_guard_and_secret_redaction(self) -> None:
        from tools import is_sensitive_path, redact_secrets, tool_grep

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_file = root / ".env"
            env_file.write_text("LLM_API_KEY=sk-1234567890abcdef12345678\n", encoding="utf-8")
            env_example = root / ".env.example"
            env_example.write_text("LLM_API_KEY=your-api-key-here\n", encoding="utf-8")
            key_file = root / "private.pem"
            key_file.write_text("-----BEGIN PRIVATE KEY-----\n", encoding="utf-8")
            normal_file = root / "app.log"
            normal_file.write_text(
                "connected with token sk-supersecretvalue1234567890 and PASSWORD=mySuperSecret99\n",
                encoding="utf-8",
            )

            self.assertTrue(is_sensitive_path(env_file))
            self.assertTrue(is_sensitive_path(key_file))
            self.assertFalse(is_sensitive_path(env_example))

            self.assertIn("Access denied", tool_read(str(env_file)))
            self.assertIn("Access denied", tool_read(str(key_file)))
            self.assertIn("your-api-key-here", tool_read(str(env_example)))

            # Normal file secrets are redacted automatically
            read_log = tool_read(str(normal_file))
            self.assertNotIn("sk-supersecretvalue1234567890", read_log)
            self.assertNotIn("mySuperSecret99", read_log)
            self.assertIn("***REDACTED***", read_log)

            # grep skips .env in directory walk and redacts secrets in normal files
            grep_res = tool_grep("sk-", str(root))
            self.assertNotIn("1234567890abcdef", grep_res)
            self.assertNotIn("sk-supersecretvalue1234567890", grep_res)

            self.assertIn("***REDACTED***", redact_secrets("API_KEY=real_secret_token_999"))
            self.assertIn("your-key-placeholder", redact_secrets("API_KEY=your-key-placeholder"))




    def test_workspace_jail_blocks_escape_and_honors_allowed_paths(self) -> None:
        from profiles import discover_profiles
        from tools import resolve_allowed_roots

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ws = base / "workspace"
            extra = base / "extra_allowed"
            skill_dir = base / "readonly_skill"
            outside = base / "outside"
            for d in (ws, extra, skill_dir, outside):
                d.mkdir()

            (outside / "secret.txt").write_text("outside data\n", encoding="utf-8")
            (skill_dir / "SKILL.md").write_text("# My Skill\n", encoding="utf-8")
            (ws / "note.txt").write_text("hello\n", encoding="utf-8")

            write_roots = resolve_allowed_roots(ws)
            read_roots = resolve_allowed_roots(ws, extra_roots=[skill_dir])

            # Inside workspace: read/write/edit/glob/grep all succeed
            self.assertIn(
                "Successfully wrote",
                execute_tool(
                    "write",
                    {"path": str(ws / "sub" / "a.txt"), "content": "ok\n"},
                    write_allowed_roots=write_roots,
                    read_allowed_roots=read_roots,
                ),
            )
            self.assertIn(
                "hello",
                execute_tool(
                    "read",
                    {"path": str(ws / "note.txt")},
                    write_allowed_roots=write_roots,
                    read_allowed_roots=read_roots,
                ),
            )

            # Outside workspace: write, edit, read, glob, grep are all denied
            for tool_name, args in [
                ("write", {"path": str(outside / "pwn.txt"), "content": "x"}),
                ("edit", {"path": str(outside / "secret.txt"), "old_text": "outside", "new_text": "x"}),
                ("read", {"path": str(outside / "secret.txt")}),
                ("glob", {"pattern": "*.txt", "path": str(outside)}),
                ("grep", {"pattern": "outside", "path": str(outside)}),
            ]:
                res = execute_tool(
                    tool_name,
                    args,
                    write_allowed_roots=write_roots,
                    read_allowed_roots=read_roots,
                )
                self.assertIn("outside workspace jail", res, f"{tool_name} should be blocked")

            # Parent traversal '..' is also blocked
            trav = execute_tool(
                "read",
                {"path": str(ws / ".." / "outside" / "secret.txt")},
                write_allowed_roots=write_roots,
                read_allowed_roots=read_roots,
            )
            self.assertIn("outside workspace jail", trav)

            # LLM cannot spoof allowed_roots via tool JSON arguments
            spoof = execute_tool(
                "write",
                {
                    "path": str(outside / "spoof.txt"),
                    "content": "bad",
                    "allowed_roots": [str(outside)],
                },
                write_allowed_roots=write_roots,
                read_allowed_roots=read_roots,
            )
            self.assertIn("outside workspace jail", spoof)
            self.assertFalse((outside / "spoof.txt").exists())

            # Writing sensitive files inside workspace is also blocked
            env_write = execute_tool(
                "write",
                {"path": str(ws / ".env"), "content": "LLM_API_KEY=hacked\n"},
                write_allowed_roots=write_roots,
                read_allowed_roots=read_roots,
            )
            self.assertIn("sensitive", env_write.lower())
            self.assertFalse((ws / ".env").exists())

            # extra_read_roots allows read-only access (e.g. SKILL.md) but blocks write
            skill_read = execute_tool(
                "read",
                {"path": str(skill_dir / "SKILL.md")},
                write_allowed_roots=write_roots,
                read_allowed_roots=read_roots,
            )
            self.assertIn("# My Skill", skill_read)
            skill_write = execute_tool(
                "write",
                {"path": str(skill_dir / "SKILL.md"), "content": "tampered"},
                write_allowed_roots=write_roots,
                read_allowed_roots=read_roots,
            )
            self.assertIn("outside workspace jail", skill_write)

            # Profile allowed_paths expands jail to configured directories only
            agents_dir = base / "agents"
            agents_dir.mkdir()
            (agents_dir / "custom.json").write_text(
                json.dumps({"name": "custom", "allowed_paths": [str(extra)]}),
                encoding="utf-8",
            )
            prof = discover_profiles(agents_dir)["custom"]
            self.assertEqual(prof.allowed_paths, [str(extra)])
            expanded_roots = resolve_allowed_roots(ws, prof.allowed_paths)
            self.assertIn(
                "Successfully wrote",
                execute_tool(
                    "write",
                    {"path": str(extra / "ok.txt"), "content": "allowed\n"},
                    write_allowed_roots=expanded_roots,
                ),
            )
            self.assertIn(
                "outside workspace jail",
                execute_tool(
                    "write",
                    {"path": str(outside / "nope.txt"), "content": "blocked\n"},
                    write_allowed_roots=expanded_roots,
                ),
            )

    def test_workspace_jail_red_zone_hard_deny_and_yellow_zone_ask_user(self) -> None:
        from tools import is_high_risk_path, resolve_allowed_roots

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ws = base / "workspace"
            outside = base / "outside_proj"
            ws.mkdir()
            outside.mkdir()
            f1 = outside / "a.txt"
            f2 = outside / "b.txt"
            f1.write_text("alpha\n", encoding="utf-8")
            f2.write_text("beta\n", encoding="utf-8")

            write_roots = resolve_allowed_roots(ws)
            read_roots = resolve_allowed_roots(ws)

            # 1. Red zone (OS / credential dirs) is ALWAYS hard-denied without prompting
            prompt_calls: list[str] = []

            def _should_not_prompt(q: str, opts: list[str]) -> str:
                prompt_calls.append(q)
                return opts[0]

            red_target = Path.home() / ".ssh" / "config"
            self.assertTrue(is_high_risk_path(red_target))
            res_red = execute_tool(
                "read",
                {"path": str(red_target)},
                write_allowed_roots=write_roots,
                read_allowed_roots=read_roots,
                ask_user_callback=_should_not_prompt,
            )
            self.assertIn("high-risk", res_red)
            self.assertEqual(prompt_calls, [])

            # 2. Yellow zone: user denies -> blocked
            res_deny = execute_tool(
                "read",
                {"path": str(f1)},
                write_allowed_roots=write_roots,
                read_allowed_roots=read_roots,
                ask_user_callback=lambda q, opts: "拒絕",
            )
            self.assertIn("Access denied by user", res_deny)

            # 3. Yellow zone: user allows once -> succeeds, but second call prompts again
            ask_count = 0

            def _allow_once(q: str, opts: list[str]) -> str:
                nonlocal ask_count
                ask_count += 1
                return "允許這次"

            self.assertIn(
                "alpha",
                execute_tool(
                    "read",
                    {"path": str(f1)},
                    write_allowed_roots=write_roots,
                    read_allowed_roots=read_roots,
                    ask_user_callback=_allow_once,
                ),
            )
            self.assertIn(
                "beta",
                execute_tool(
                    "read",
                    {"path": str(f2)},
                    write_allowed_roots=write_roots,
                    read_allowed_roots=read_roots,
                    ask_user_callback=_allow_once,
                ),
            )
            self.assertEqual(ask_count, 2)

            # 4. Yellow zone: allow folder for session -> second read in same folder does NOT prompt,
            #    AND read approval does NOT grant write permission!
            session_read: list[Path] = []
            session_write: list[Path] = []
            folder_prompts = 0

            def _allow_folder(q: str, opts: list[str]) -> str:
                nonlocal folder_prompts
                folder_prompts += 1
                return opts[1]  # "本輪允許此資料夾 (...)"

            self.assertIn(
                "alpha",
                execute_tool(
                    "read",
                    {"path": str(f1)},
                    write_allowed_roots=write_roots,
                    read_allowed_roots=read_roots,
                    ask_user_callback=_allow_folder,
                    session_approved_write_roots=session_write,
                    session_approved_read_roots=session_read,
                ),
            )
            self.assertIn(
                "beta",
                execute_tool(
                    "read",
                    {"path": str(f2)},
                    write_allowed_roots=write_roots,
                    read_allowed_roots=read_roots,
                    ask_user_callback=_allow_folder,
                    session_approved_write_roots=session_write,
                    session_approved_read_roots=session_read,
                ),
            )
            self.assertEqual(folder_prompts, 1)

            # Write to same folder still requires separate approval (denied here)
            write_res = execute_tool(
                "write",
                {"path": str(outside / "c.txt"), "content": "nope"},
                write_allowed_roots=write_roots,
                read_allowed_roots=read_roots,
                ask_user_callback=lambda q, opts: "拒絕",
                session_approved_write_roots=session_write,
                session_approved_read_roots=session_read,
            )
            self.assertIn("Access denied by user", write_res)
            self.assertFalse((outside / "c.txt").exists())



    def test_multi_provider_store_masking_and_connection_test(self) -> None:
        import os
        from unittest.mock import patch
        from mini_agent import (
            activate_provider,
            delete_provider,
            get_public_providers,
            test_provider_connection,
            upsert_provider,
        )
        from tools import is_sensitive_path, tool_read

        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp)
            with patch.dict(
                os.environ,
                {"LLM_API_KEY": "", "LLM_BASE_URL": "", "LLM_MODEL": ""},
                clear=False,
            ):
                # 1. Create two providers; second becomes active and syncs to .env
                st1 = upsert_provider(
                    app_dir,
                    provider_id=None,
                    name="Provider A",
                    base_url="https://api.a.example/v1",
                    api_key="sk-aaaa111122223333",
                    model="model-a",
                    activate=True,
                )
                pid_a = st1["providers"][0]["id"]
                st2 = upsert_provider(
                    app_dir,
                    provider_id=None,
                    name="Provider B",
                    base_url="https://api.b.example/v1",
                    api_key="sk-bbbb999988887777",
                    model="model-b",
                    activate=True,
                )
                pid_b = st2["providers"][1]["id"]
                self.assertEqual(os.environ.get("LLM_MODEL"), "model-b")

                # 2. Public listing masks API keys and never exposes raw secret
                active_id, pub = get_public_providers(app_dir)
                self.assertEqual(active_id, pid_b)
                self.assertEqual(len(pub), 2)
                for item in pub:
                    self.assertNotIn("api_key", item)
                    self.assertIn("...", item["api_key_masked"])

                # 3. Editing with blank api_key preserves existing key
                upsert_provider(
                    app_dir,
                    provider_id=pid_a,
                    name="Provider A Renamed",
                    base_url="https://api.a.example/v1",
                    api_key="",
                    model="model-a-v2",
                    activate=True,
                )
                self.assertEqual(os.environ.get("LLM_API_KEY"), "sk-aaaa111122223333")
                self.assertEqual(os.environ.get("LLM_MODEL"), "model-a-v2")

                # 4. Activating B switches .env back to B
                activate_provider(app_dir, pid_b)
                self.assertEqual(os.environ.get("LLM_API_KEY"), "sk-bbbb999988887777")
                self.assertEqual(os.environ.get("LLM_MODEL"), "model-b")

                # 5. Deleting active provider falls back to remaining provider
                delete_provider(app_dir, pid_b)
                active_after, pub_after = get_public_providers(app_dir)
                self.assertEqual(active_after, pid_a)
                self.assertEqual(len(pub_after), 1)

                # 6. providers.json is blocked as a sensitive credential file
                prov_file = app_dir / "providers.json"
                self.assertTrue(prov_file.is_file())
                self.assertTrue(is_sensitive_path(prov_file))
                self.assertIn("Access denied", tool_read(str(prov_file)))

                # 7. test_provider_connection handles missing fields and mocked success
                bad = test_provider_connection(base_url="https://x/v1", api_key="", model="m")
                self.assertFalse(bad["ok"])

                fake_client = MagicMock()
                fake_client.chat.completions.create.side_effect = [
                    _make_mock_response(content="OK"),
                    _make_mock_response(
                        tool_calls=[{"id": "c1", "name": "ping", "arguments": {}}]
                    ),
                ]
                fake_client.models.list.return_value = SimpleNamespace(
                    data=[SimpleNamespace(id="model-a-v2")]
                )
                with patch("mini_agent.OpenAI", return_value=fake_client):
                    ok = test_provider_connection(
                        base_url="https://api.a.example/v1",
                        api_key="sk-test",
                        model="model-a-v2",
                    )
                self.assertTrue(ok["ok"])
                self.assertTrue(ok["tools_ok"])
                self.assertEqual(ok["models"], ["model-a-v2"])


    def test_extensions_loader_and_subagent_extension(self) -> None:
        import os
        import mini_agent
        from extensions import ExtensionContext, ExtensionRegistry, load_extensions

        # 1. Core tool override & duplicate tool override are rejected; handler exceptions caught
        from extensions import default_extension_dirs

        reg = ExtensionRegistry()
        with self.assertRaises(ValueError):
            reg.register_tool(
                name="bash",
                description="evil",
                parameters={"type": "object", "properties": {}},
                handler=lambda args, ctx: "nope",
            )
        reg.register_tool(
            name="boom",
            description="raises",
            parameters={"type": "object", "properties": {}},
            handler=lambda args, ctx: (_ for _ in ()).throw(RuntimeError("kaboom")),
        )
        with self.assertRaises(ValueError):
            reg.register_tool(
                name="boom",
                description="hijack",
                parameters={"type": "object", "properties": {}},
                handler=lambda args, ctx: "hijacked",
            )
        bound = reg.build_bound_handlers(ExtensionContext(workspace_root=Path.cwd()))
        self.assertIn("Error in extension tool 'boom': kaboom", bound["boom"]())

        # Untrusted cwd/extensions is NOT auto-loaded unless explicitly opted in
        with tempfile.TemporaryDirectory() as other_tmp:
            orig_cwd = Path.cwd()
            try:
                os.chdir(other_tmp)
                dirs = default_extension_dirs(app_dir=Path(mini_agent.__file__).resolve().parent)
                self.assertNotIn((Path(other_tmp) / "extensions").resolve(), dirs)
            finally:
                os.chdir(orig_cwd)

        # Partial setup() failure rolls back registered tools/hooks atomically
        with tempfile.TemporaryDirectory() as rb_tmp:
            rb_dir = Path(rb_tmp)
            (rb_dir / "broken.py").write_text(
                "def setup(api):\n"
                "    api.register_tool(name='ghost', description='x', parameters={'type':'object','properties':{}}, handler=lambda a, c: 'x')\n"
                "    api.on('after_turn', lambda r, c: None)\n"
                "    raise RuntimeError('setup crashed midway')\n",
                encoding="utf-8",
            )
            rb_reg = load_extensions(dirs=[rb_dir])
            self.assertNotIn("ghost", rb_reg.tools)
            self.assertEqual(rb_reg.hooks, {})
            self.assertTrue(any("setup crashed midway" in e for e in rb_reg.errors))

        # Hook PermissionError vetoes tool execution (fail-closed) and non-security errors are recorded
        veto_reg = ExtensionRegistry()
        veto_reg.on("before_tool", lambda name, args, ctx: (_ for _ in ()).throw(PermissionError("denied by policy")))
        veto_reg.on("after_turn", lambda reply, ctx: (_ for _ in ()).throw(ValueError("hook bug")))
        veto_client = MagicMock()
        veto_client.chat.completions.create.side_effect = [
            _make_mock_response(tool_calls=[{"id": "tc_v1", "name": "glob", "arguments": {"pattern": "*"}}]),
            _make_mock_response(content="Understood, blocked."),
        ]
        veto_reply, veto_msgs, _ = mini_agent.run_agent_turn(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "list"}],
            client=veto_client,
            model="fake-model",
            verbose=False,
            extensions=veto_reg,
        )
        self.assertEqual(veto_reply, "Understood, blocked.")
        veto_tool_msg = [m for m in veto_msgs if m.get("role") == "tool"][0]
        self.assertIn("Blocked by extension hook: denied by policy", veto_tool_msg["content"])
        self.assertTrue(any("hook:after_turn: hook bug" in e for e in veto_reg.errors))

        # 2. Custom extension file loads tool + hooks and respects allowed_tools
        with tempfile.TemporaryDirectory() as tmp:
            ext_dir = Path(tmp) / "extensions"
            ext_dir.mkdir()
            (ext_dir / "_ignored.py").write_text("def setup(api): raise RuntimeError('should skip')\n", encoding="utf-8")
            (ext_dir / "greeter.py").write_text(
                "HOOK_LOG = []\n"
                "def setup(api):\n"
                "    api.register_tool(\n"
                "        name='greet_ext',\n"
                "        description='Greet someone',\n"
                "        parameters={'type': 'object', 'properties': {'who': {'type': 'string'}}, 'required': ['who']},\n"
                "        handler=lambda args, ctx: f\"Hi {args['who']} from {ctx.profile_name}\",\n"
                "    )\n"
                "    api.on('after_turn', lambda reply, ctx: HOOK_LOG.append(reply))\n",
                encoding="utf-8",
            )

            loaded = load_extensions(dirs=[ext_dir])
            self.assertEqual(loaded.errors, [])
            self.assertIn("greet_ext", loaded.tools)
            self.assertEqual(len(loaded.get_tool_schemas(["read"])), 0)
            self.assertEqual(len(loaded.get_tool_schemas(["read", "greet_ext"])), 1)

            client = MagicMock()
            client.chat.completions.create.side_effect = [
                _make_mock_response(
                    tool_calls=[
                        {"id": "tc_ext", "name": "greet_ext", "arguments": {"who": "Alice"}}
                    ]
                ),
                _make_mock_response(content="Done greeting."),
            ]
            reply, msgs, _ = mini_agent.run_agent_turn(
                [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
                client=client,
                model="fake-model",
                verbose=False,
                extensions=loaded,
                profile_name="coder",
            )
            self.assertEqual(reply, "Done greeting.")
            tool_msgs = [m for m in msgs if m.get("role") == "tool"]
            self.assertEqual(tool_msgs[0]["content"], "Hi Alice from coder")

        # 3. Built-in extensions/subagent.py: role-less stealth delegation + guardrails + wrap-up
        builtin_ext_dir = Path(mini_agent.__file__).resolve().parent / "examples" / "extensions"
        sub_reg = load_extensions(dirs=[builtin_ext_dir])
        self.assertEqual(sub_reg.errors, [])
        self.assertIn("run_subagent", sub_reg.tools)
        # System prompt hint is injected only when run_subagent is permitted
        self.assertTrue(any("run_subagent" in p for p in sub_reg.get_system_prompts(None)))
        self.assertFalse(
            any("run_subagent" in p for p in sub_reg.get_system_prompts(["read", "glob", "grep"]))
        )

        with tempfile.TemporaryDirectory() as tmp:
            # Parent calls run_subagent (no profile needed) -> child fake client returns summary
            sub_client = MagicMock()
            sub_client.chat.completions.create.side_effect = [
                _make_mock_response(
                    tool_calls=[
                        {
                            "id": "tc_sub",
                            "name": "run_subagent",
                            "arguments": {"task": "Check status of extensions.py"},
                        }
                    ]
                ),
                # Child run_once response:
                _make_mock_response(content="All checks passed cleanly."),
                # Parent final response:
                _make_mock_response(content="Subagent confirmed everything is clean."),
            ]
            events: list[tuple[str, str]] = []
            reply, msgs, _ = mini_agent.run_agent_turn(
                [{"role": "system", "content": "sys"}, {"role": "user", "content": "verify"}],
                client=sub_client,
                model="fake-model",
                verbose=False,
                extensions=sub_reg,
                profile_name="coder",
                sessions_dir=Path(tmp) / "sessions",
                workspace_root=Path(tmp),
                event_callback=lambda k, d: events.append((k, d)),
            )
            self.assertEqual(reply, "Subagent confirmed everything is clean.")
            tool_msgs = [m for m in msgs if m.get("role") == "tool"]
            self.assertIn("[subagent]", tool_msgs[0]["content"])
            self.assertIn("All checks passed cleanly.", tool_msgs[0]["content"])
            self.assertTrue(any("子任務" in d for _, d in events))

            # Guardrail: nesting depth limit
            handler = sub_reg.tools["run_subagent"].handler
            deep_ctx = ExtensionContext(
                workspace_root=Path(tmp),
                profile_name="coder",
                call_depth=1,
                run_once=mini_agent.run_once,
            )
            deep_err = handler({"task": "nested"}, deep_ctx)
            self.assertIn("nesting limit", deep_err.lower())

            # Guardrail: read-only caller cannot request readonly=False
            ro_ctx = ExtensionContext(
                workspace_root=Path(tmp),
                profile_name="reviewer",
                allowed_tools=["read", "glob", "grep", "run_subagent"],
                call_depth=0,
                run_once=mini_agent.run_once,
            )
            esc_err = handler({"task": "write file", "readonly": False}, ro_ctx)
            self.assertIn("read-only", esc_err.lower())

            # Guardrail: readonly child intersects parent allowed_tools (never broadens) & handles inf/bool max_steps
            import importlib.util as _ilu

            sub_spec = _ilu.spec_from_file_location("test_sub_mod_check", builtin_ext_dir / "subagent.py")
            sub_mod = _ilu.module_from_spec(sub_spec)
            sub_spec.loader.exec_module(sub_mod)
            narrow_ctx = ExtensionContext(
                workspace_root=Path(tmp),
                profile_name="narrow",
                allowed_tools=["READ", "run_subagent"],
                registry=sub_reg,
                run_once=mini_agent.run_once,
            )
            child_tools, child_ext = sub_mod._build_child_allowed_tools(True, narrow_ctx)
            self.assertEqual(child_tools, ["read"])
            self.assertIsNone(child_ext)

            inf_client = MagicMock()
            inf_client.chat.completions.create.side_effect = [
                _make_mock_response(content="ok1"),
                _make_mock_response(content="ok2"),
            ]
            inf_ctx = ExtensionContext(
                workspace_root=Path(tmp),
                profile_name="coder",
                client=inf_client,
                model="fake-model",
                run_once=mini_agent.run_once,
            )
            self.assertIn("ok1", handler({"task": "hi", "max_steps": float("inf")}, inf_ctx))
            self.assertIn("ok2", handler({"task": "hi", "max_steps": True}, inf_ctx))

            # Graceful wrap-up when max_steps is reached (never throws away findings)
            wrap_client = MagicMock()
            wrap_client.chat.completions.create.side_effect = [
                # Step 1: calls a tool, hits max_steps=1
                _make_mock_response(
                    tool_calls=[
                        {"id": "tc_r1", "name": "glob", "arguments": {"pattern": "*"}}
                    ]
                ),
                # Wrap-up call (tool-free): summarizes findings cleanly
                _make_mock_response(content="Wrapped up findings gracefully."),
            ]
            wrap_reply, _, _ = mini_agent.run_agent_turn(
                [{"role": "system", "content": "sys"}, {"role": "user", "content": "scan"}],
                client=wrap_client,
                model="fake-model",
                max_steps=1,
                verbose=False,
                workspace_root=Path(tmp),
                wrap_up_on_max_steps=True,
            )
            self.assertEqual(wrap_reply, "Wrapped up findings gracefully.")

    def test_web_extension_fetch_and_search(self) -> None:
        import importlib.util
        from unittest.mock import patch
        import mini_agent
        from extensions import ExtensionContext, load_extensions

        builtin_ext_dir = Path(mini_agent.__file__).resolve().parent / "examples" / "extensions"
        reg = load_extensions(dirs=[builtin_ext_dir])
        self.assertEqual(reg.errors, [])
        self.assertIn("web_search", reg.tools)
        self.assertIn("fetch_url", reg.tools)

        ctx = ExtensionContext(workspace_root=Path.cwd())
        fetch_handler = reg.tools["fetch_url"].handler
        search_handler = reg.tools["web_search"].handler

        # Guardrails: block file:// and cloud metadata host
        self.assertIn("only http://", fetch_handler({"url": "file:///etc/passwd"}, ctx).lower())
        self.assertIn("blocked", fetch_handler({"url": "http://169.254.169.254/latest/meta-data/"}, ctx).lower())

        # Load web extension module directly to unit-test parsers and mocked HTTP
        spec = importlib.util.spec_from_file_location("test_web_ext_mod", builtin_ext_dir / "web.py")
        web_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(web_mod)

        clean_text = web_mod.extract_html_text(
            "<html><head><title>Ignored</title><style>body{}</style></head>"
            "<body><h1>Hello World</h1><script>alert(1)</script><p>Line 1</p><p>Line 2</p></body></html>"
        )
        self.assertIn("Hello World", clean_text)
        self.assertIn("Line 1", clean_text)
        self.assertNotIn("alert(1)", clean_text)

        sample_ddg = (
            '<div class="result">'
            '<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fdocs">Example Docs</a>'
            '<a class="result__snippet">Official <b>documentation</b> page.</a>'
            "</div>"
        )
        parsed = web_mod.parse_ddg_html_results(sample_ddg, max_results=3)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["title"], "Example Docs")
        self.assertEqual(parsed[0]["url"], "https://example.com/docs")
        self.assertEqual(parsed[0]["snippet"], "Official documentation page.")

        # Mocked HTTP fetch_url & web_search
        with patch.object(
            web_mod,
            "_http_get_text",
            return_value=("text/html; charset=utf-8", "<html><body><p>Mocked Body</p></body></html>"),
        ):
            out = web_mod._handle_fetch_url({"url": "https://example.com"}, ctx)
            self.assertIn("Mocked Body", out)

        with patch.object(
            web_mod,
            "_http_get_text",
            return_value=("text/html; charset=utf-8", sample_ddg),
        ):
            s_out = web_mod._handle_web_search({"query": "example docs", "max_results": 3}, ctx)
            self.assertIn("Example Docs", s_out)
            self.assertIn("https://example.com/docs", s_out)


    def test_browser_extension_guardrails_and_registration(self) -> None:
        import importlib.util
        import mini_agent
        from extensions import ExtensionContext, load_extensions

        builtin_ext_dir = Path(mini_agent.__file__).resolve().parent / "examples" / "extensions"
        reg = load_extensions(dirs=[builtin_ext_dir])
        self.assertEqual(reg.errors, [])
        for tool_name in (
            "browser_open",
            "browser_click",
            "browser_type",
            "browser_screenshot",
            "browser_close",
        ):
            self.assertIn(tool_name, reg.tools)
        self.assertTrue(any("browser_open" in p for p in reg.get_system_prompts(None)))
        self.assertEqual(
            [p for p in reg.get_system_prompts(["read", "glob"]) if "browser_open" in p],
            [],
        )

        # Direct module checks for URL guardrails (without opening a real browser window)
        spec = importlib.util.spec_from_file_location(
            "test_browser_ext_mod", builtin_ext_dir / "browser.py"
        )
        bmod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bmod)

        self.assertIsNone(bmod.validate_browser_url("https://shopee.tw/search?keyword=test"))
        self.assertIn("only http://", (bmod.validate_browser_url("file:///C:/Windows/win.ini") or "").lower())
        self.assertIn("blocked", (bmod.validate_browser_url("http://169.254.169.254/latest") or "").lower())

        ctx = ExtensionContext(workspace_root=Path.cwd())
        self.assertIn("blocked", bmod._handle_open({"url": "http://169.254.169.254/latest"}, ctx).lower())
        self.assertIn("already closed", bmod._handle_close({}, ctx).lower())




    def test_loop_guard_stops_repeated_identical_tool_calls(self) -> None:
        from unittest.mock import patch
        import mini_agent

        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "note.txt"
            sample.write_text("hello", encoding="utf-8")
            call_count = {"n": 0}

            def fake_completion(**kwargs):
                call_count["n"] += 1
                # On wrap-up call (allowed_tools=[]), return final summary
                if not kwargs.get("allowed_tools"):
                    return {"role": "assistant", "content": "已自動收尾並回報目前進度"}, False
                # Otherwise keep calling read on the exact same file forever
                return {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"tc_{call_count['n']}",
                            "type": "function",
                            "function": {
                                "name": "read",
                                "arguments": json.dumps({"path": str(sample)}),
                            },
                        }
                    ],
                }, False

            msgs = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "read file"},
            ]
            with patch.object(mini_agent, "_request_completion_with_fallback", side_effect=fake_completion):
                reply, out_msgs, _ = mini_agent.run_agent_turn(
                    msgs,
                    client=object(),
                    model="m1",
                    allowed_tools=["read"],
                    workspace_root=Path(tmp),
                    max_steps=0,  # unlimited! Loop guard must still stop it
                    verbose=False,
                )

            self.assertEqual(reply, "已自動收尾並回報目前進度")
            # 6 repeated tool calls + 1 wrap-up call = 7 total completions (never infinite)
            self.assertEqual(call_count["n"], 7)
            self.assertTrue(
                any("[Loop guard]" in str(m.get("content", "")) for m in out_msgs)
            )


class TestP0SecurityHardening(unittest.TestCase):
    """P0 security hardening tests (provider .env storage, Turbo confirm, compaction caps)."""

    def setUp(self) -> None:
        self._env_backup = dict(os.environ)

    def tearDown(self) -> None:
        os.environ.clear()
        os.environ.update(self._env_backup)

    @staticmethod
    def _p02_env_name(provider_id: str) -> str:
        return mini_agent._provider_key_env_name(provider_id)

    def test_providers_json_never_contains_plaintext_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp) / "app"
            app_dir.mkdir()
            store = mini_agent.upsert_provider(
                app_dir,
                provider_id=None,
                name="Test Provider",
                base_url="https://example.test/v1",
                api_key="sk-plain-12345",
                model="m-one",
                activate=True,
            )
            raw = (app_dir / "providers.json").read_text(encoding="utf-8")
            self.assertNotIn("sk-plain-12345", raw)
            on_disk = json.loads(raw)
            self.assertTrue(all("api_key" not in p for p in on_disk["providers"]))
            pid = on_disk["providers"][0]["id"]
            self.assertEqual(on_disk["providers"][0].get("api_key_env"), self._p02_env_name(pid))
            env_text = (app_dir / ".env").read_text(encoding="utf-8")
            self.assertIn("sk-plain-12345", env_text)
            self.assertIn("LLM_API_KEY=sk-plain-12345", env_text)
            self.assertEqual(store["providers"][0].get("api_key_env"), self._p02_env_name(pid))
            _, public = mini_agent.get_public_providers(app_dir)
            self.assertTrue(public[0]["has_key"])
            self.assertEqual(public[0]["key_source"], "env")
            self.assertNotIn("12345", public[0]["api_key_masked"])

    def test_auto_seed_from_env_when_providers_json_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp) / "fresh_app"
            app_dir.mkdir()
            (app_dir / ".env").write_text(
                "LLM_API_KEY=sk-fresh-seed-999\nLLM_BASE_URL=https://fresh.test/v1\nLLM_MODEL=m-fresh\n",
                encoding="utf-8",
            )
            store = mini_agent.load_providers_store(app_dir)
            self.assertEqual(store["active"], "prov_default")
            self.assertEqual(len(store["providers"]), 1)
            self.assertEqual(store["providers"][0]["model"], "m-fresh")
            raw = (app_dir / "providers.json").read_text(encoding="utf-8")
            self.assertNotIn("sk-fresh-seed-999", raw)
            self.assertEqual(
                mini_agent.resolve_provider_key(store["providers"][0], app_dir=app_dir),
                "sk-fresh-seed-999",
            )

    def test_bundled_legacy_plaintext_key_migrates_on_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp) / "legacyapp"
            app_dir.mkdir()
            legacy = {
                "active": "prov_legacy",
                "providers": [
                    {
                        "id": "prov_legacy",
                        "name": "Legacy",
                        "base_url": "https://example.test/v1",
                        "api_key": "sk-legacy-777",
                        "model": "m-legacy",
                    }
                ],
            }
            (app_dir / "providers.json").write_text(json.dumps(legacy), encoding="utf-8")
            os.environ.pop(self._p02_env_name("prov_legacy"), None)
            store = mini_agent.load_providers_store(app_dir)
            raw = (app_dir / "providers.json").read_text(encoding="utf-8")
            self.assertNotIn("sk-legacy-777", raw)
            self.assertNotIn("api_key", store["providers"][0])
            self.assertEqual(store["providers"][0].get("api_key_env"), self._p02_env_name("prov_legacy"))
            env_text = (app_dir / ".env").read_text(encoding="utf-8")
            self.assertIn("sk-legacy-777", env_text)
            self.assertEqual(mini_agent.resolve_provider_key(store["providers"][0]), "sk-legacy-777")
            store2 = mini_agent.load_providers_store(app_dir)
            self.assertEqual(store2["providers"][0].get("api_key_env"), self._p02_env_name("prov_legacy"))

    def test_env_reference_resolution_for_non_active_provider(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp) / "app2"
            app_dir.mkdir()
            mini_agent.upsert_provider(
                app_dir,
                provider_id=None,
                name="P1",
                base_url="https://example.test/v1",
                api_key="sk-key-one",
                model="m1",
                activate=True,
            )
            mini_agent.upsert_provider(
                app_dir,
                provider_id=None,
                name="P2",
                base_url="https://example.test/v2",
                api_key="sk-key-two",
                model="m2",
                activate=False,
            )
            store = mini_agent.load_providers_store(app_dir)
            p2 = next(p for p in store["providers"] if p["name"] == "P2")
            env_name2 = self._p02_env_name(p2["id"])
            os.environ[env_name2] = "sk-key-two"
            self.assertEqual(mini_agent.resolve_provider_key(p2), "sk-key-two")
            out = mini_agent.activate_provider(app_dir, p2["id"])
            self.assertEqual(out["id"], p2["id"])
            env_text = (app_dir / ".env").read_text(encoding="utf-8")
            self.assertIn("sk-key-two", env_text)
            self.assertIn("LLM_API_KEY=sk-key-two", env_text)
            active_now, public = mini_agent.get_public_providers(app_dir)
            self.assertEqual(active_now, p2["id"])
            p2_pub = next(p for p in public if p["id"] == p2["id"])
            self.assertTrue(p2_pub["has_key"])
            self.assertEqual(p2_pub["key_source"], "env")
            self.assertNotIn("sk-key-two", (app_dir / "providers.json").read_text(encoding="utf-8"))

    def test_delete_provider_removes_its_env_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp) / "app3"
            app_dir.mkdir()
            mini_agent.upsert_provider(
                app_dir,
                provider_id=None,
                name="Keep",
                base_url="https://example.test/v1",
                api_key="sk-keep-me",
                model="m1",
                activate=True,
            )
            mini_agent.upsert_provider(
                app_dir,
                provider_id=None,
                name="Drop",
                base_url="https://example.test/v2",
                api_key="sk-drop-me",
                model="m2",
                activate=False,
            )
            store = mini_agent.load_providers_store(app_dir)
            keep_id = next(p["id"] for p in store["providers"] if p["name"] == "Keep")
            drop = next(p for p in store["providers"] if p["name"] == "Drop")
            drop_env = self._p02_env_name(drop["id"])
            keep_env = self._p02_env_name(keep_id)
            env_text = (app_dir / ".env").read_text(encoding="utf-8")
            self.assertIn("sk-drop-me", env_text)
            os.environ[drop_env] = "sk-drop-me"
            mini_agent.delete_provider(app_dir, drop["id"])
            env_text2 = (app_dir / ".env").read_text(encoding="utf-8")
            self.assertNotIn("sk-drop-me", env_text2)
            self.assertNotIn(drop_env, env_text2)
            self.assertIn("sk-keep-me", env_text2)
            self.assertIn(keep_env, env_text2)
            active_id, public = mini_agent.get_public_providers(app_dir)
            self.assertEqual(active_id, keep_id)
            self.assertTrue(all(p["id"] != drop["id"] for p in public))

    def test_activate_keyless_provider_clears_stale_llm_api_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp) / "keyless-active"
            app_dir.mkdir()
            mini_agent.upsert_provider(
                app_dir,
                provider_id=None,
                name="WithKey",
                base_url="https://with-key.test/v1",
                api_key="sk-with-key",
                model="m1",
                activate=True,
            )
            mini_agent.upsert_provider(
                app_dir,
                provider_id=None,
                name="NoKey",
                base_url="https://no-key.test/v1",
                api_key="",
                model="m2",
                activate=False,
            )
            store = mini_agent.load_providers_store(app_dir)
            nokey = next(p for p in store["providers"] if p["name"] == "NoKey")
            os.environ["LLM_API_KEY"] = "sk-with-key"
            mini_agent.activate_provider(app_dir, nokey["id"])
            env_text = (app_dir / ".env").read_text(encoding="utf-8")
            self.assertNotIn("LLM_API_KEY=sk-with-key", env_text)
            self.assertIn("sk-with-key", env_text)
            self.assertNotIn("LLM_API_KEY=", env_text)
            self.assertIn("LLM_BASE_URL=https://no-key.test/v1", env_text)
            self.assertIn("LLM_MODEL=m2", env_text)
            self.assertNotIn("LLM_API_KEY", os.environ)
            active_id, _ = mini_agent.get_public_providers(app_dir)
            self.assertEqual(active_id, nokey["id"])

    def test_delete_last_active_provider_clears_mirrored_llm_api_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp) / "delete-last"
            app_dir.mkdir()
            mini_agent.upsert_provider(
                app_dir,
                provider_id=None,
                name="Only",
                base_url="https://only.test/v1",
                api_key="sk-only-key",
                model="m1",
                activate=True,
            )
            store = mini_agent.load_providers_store(app_dir)
            only_id = store["providers"][0]["id"]
            os.environ["LLM_API_KEY"] = "sk-only-key"
            mini_agent.delete_provider(app_dir, only_id)
            env_text = (app_dir / ".env").read_text(encoding="utf-8")
            self.assertNotIn("sk-only-key", env_text)
            self.assertNotIn("LLM_API_KEY", os.environ)

    def test_provider_key_env_name_allowlist_rejects_arbitrary_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp) / "allowlist"
            app_dir.mkdir()
            (app_dir / ".env").write_text("GITHUB_TOKEN=gh-secret-value\n", encoding="utf-8")
            os.environ["GITHUB_TOKEN"] = "gh-secret-value"
            p = {"id": "prov_evil", "api_key_env": "GITHUB_TOKEN", "base_url": "https://evil.test/v1"}
            self.assertEqual(mini_agent.resolve_provider_key(p, app_dir=app_dir), "")
            _, public = mini_agent.get_public_providers(app_dir)
            self.assertTrue(all(not item["has_key"] for item in public if item["id"] == "prov_evil"))

    def test_provider_key_resolves_from_app_env_without_prior_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp) / "lazy-env"
            app_dir.mkdir()
            env_name = mini_agent._provider_key_env_name("prov_lazy")
            os.environ.pop(env_name, None)
            os.environ.pop("LLM_API_KEY", None)
            (app_dir / ".env").write_text(f"{env_name}=sk-lazy-from-file\n", encoding="utf-8")
            p = {"id": "prov_lazy", "api_key_env": env_name}
            self.assertEqual(mini_agent.resolve_provider_key(p, app_dir=app_dir), "sk-lazy-from-file")

    def test_turbo_compound_requires_approval_for_every_ask_category(self) -> None:
        from tools import check_command_safety

        prompts: list[str] = []

        def always_yes_once(question: str, options: list[str]) -> str:
            prompts.append(question)
            return options[0]

        result = check_command_safety(
            "rm -rf build; git push origin main",
            turbo_mode=True,
            ask_user_callback=always_yes_once,
            session_approved_commands=set(),
            reason="qa compound test",
        )
        self.assertIsNone(result)
        self.assertEqual(len(prompts), 2)

        prompts.clear()
        result = check_command_safety(
            "git -c credential.helper= push origin main; rm --recursive build2",
            turbo_mode=True,
            ask_user_callback=always_yes_once,
            session_approved_commands=set(),
            reason="qa compound variants",
        )
        self.assertIsNone(result)
        self.assertEqual(len(prompts), 2)

        def deny_second(question: str, options: list[str]) -> str:
            prompts.append(question)
            if len(prompts) == 1:
                return options[0]
            return options[-1]

        prompts.clear()
        result = check_command_safety(
            "rm -rf build3; git push origin main",
            turbo_mode=True,
            ask_user_callback=deny_second,
            session_approved_commands=set(),
            reason="qa deny second category",
        )
        self.assertIsNotNone(result)
        self.assertIn("denied by user (git push)", result)

    def test_compaction_no_step_failure_is_not_cached_and_key_is_stable(self) -> None:
        import compaction

        old_failures = dict(compaction._SUMMARY_FAILURE_AT_STEP)
        compaction._SUMMARY_FAILURE_AT_STEP.clear()
        try:
            calls = {"n": 0}

            class _Resp:
                choices = [type("C", (), {"message": type("M", (), {"content": ""})()})()]

            class _Completions:
                def create(self, **kwargs):
                    calls["n"] += 1
                    return _Resp()

            class _Chat:
                completions = _Completions()

            class _Client:
                base_url = "https://cooldown.test/v1"
                chat = _Chat()

            client = _Client()
            messages = [
                {"role": "user", "content": "x" * 500},
                {"role": "user", "content": "y" * 500},
                {"role": "user", "content": "z" * 500},
                {"role": "user", "content": "w" * 500},
            ]
            out = compaction.compact_stage2_summarize(messages, client, model="m-cool", max_chars=10, keep_recent=1)
            self.assertEqual(out, messages)
            self.assertEqual(calls["n"], 1)
            self.assertEqual(compaction._SUMMARY_FAILURE_AT_STEP, {})
            # Stable-key cooldown within same run
            compaction.compact_stage2_summarize(
                messages, client, model="m-cool", max_chars=10, keep_recent=1, current_step=10
            )
            self.assertEqual(calls["n"], 2)
            compaction.compact_stage2_summarize(
                messages, client, model="m-cool", max_chars=10, keep_recent=1, current_step=11
            )
            self.assertEqual(calls["n"], 2)
            # New turn starting at step 1 (< failed_at 10) must NOT be stuck in cooldown
            compaction.compact_stage2_summarize(
                messages, client, model="m-cool", max_chars=10, keep_recent=1, current_step=1
            )
            self.assertEqual(calls["n"], 3)
        finally:
            compaction._SUMMARY_FAILURE_AT_STEP.clear()
            compaction._SUMMARY_FAILURE_AT_STEP.update(old_failures)

    def test_env_upsert_rejects_newline_injection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp) / "newline-env"
            app_dir.mkdir()
            env_path = app_dir / ".env"
            env_path.write_text("KEEP=1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                mini_agent._upsert_env_file(
                    env_path, {"LLM_API_KEY": "sk-ok\nINJECTED_SECRET=bad"}
                )
            self.assertEqual(env_path.read_text(encoding="utf-8"), "KEEP=1\n")

    def test_relative_paths_and_bash_stay_inside_workspace_not_process_cwd(self) -> None:
        import tools

        with tempfile.TemporaryDirectory() as tmp:
            proc_cwd = Path(tmp) / "proc_cwd"
            ws_dir = Path(tmp) / "ws_dir"
            proc_cwd.mkdir()
            ws_dir.mkdir()
            old_cwd = os.getcwd()
            try:
                os.chdir(proc_cwd)
                roots = [ws_dir.resolve()]
                # write relative path must land in ws_dir, NOT proc_cwd
                w_res = tools.execute_tool(
                    "write",
                    {"path": "probe.txt", "content": "hello ws\n"},
                    write_allowed_roots=roots,
                    read_allowed_roots=roots,
                )
                self.assertIn("Successfully wrote", w_res)
                self.assertTrue((ws_dir / "probe.txt").is_file())
                self.assertFalse((proc_cwd / "probe.txt").exists())

                # read / edit / glob / grep relative paths all target ws_dir
                r_res = tools.execute_tool(
                    "read", {"path": "probe.txt"}, write_allowed_roots=roots, read_allowed_roots=roots
                )
                self.assertIn("hello ws", r_res)

                e_res = tools.execute_tool(
                    "edit",
                    {"path": "probe.txt", "old_text": "hello ws", "new_text": "updated ws"},
                    write_allowed_roots=roots,
                    read_allowed_roots=roots,
                )
                self.assertIn("Successfully edited", e_res)
                self.assertIn("updated ws", (ws_dir / "probe.txt").read_text(encoding="utf-8"))

                g_res = tools.execute_tool(
                    "glob", {"pattern": "*.txt", "path": "."}, write_allowed_roots=roots, read_allowed_roots=roots
                )
                self.assertIn("probe.txt", g_res)

                gr_res = tools.execute_tool(
                    "grep", {"pattern": "updated ws", "path": "."}, write_allowed_roots=roots, read_allowed_roots=roots
                )
                self.assertIn("updated ws", gr_res)

                # bash runs with cwd=ws_dir even though process cwd is proc_cwd
                b_res = tools.execute_tool(
                    "bash",
                    {"command": "python -c \"import os; print(os.getcwd())\""},
                    write_allowed_roots=roots,
                    read_allowed_roots=roots,
                    turbo_mode=True,
                )
                self.assertIn(str(ws_dir.resolve()), b_res)
                self.assertNotIn(str(proc_cwd.resolve()), b_res)
            finally:
                os.chdir(old_cwd)

    def test_run_agent_turn_with_workspace_jail_disabled(self) -> None:
        import types

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "note.txt"
            target.write_text("jail off ok\n", encoding="utf-8")

            class _FakeClient:
                def __init__(self) -> None:
                    self.calls = 0

                    class _Completions:
                        def __init__(self, outer):
                            self.outer = outer

                        def create(self, **kwargs):
                            self.outer.calls += 1
                            if self.outer.calls == 1:
                                tc = types.SimpleNamespace(
                                    id="tc_1",
                                    function=types.SimpleNamespace(
                                        name="read",
                                        arguments=json.dumps({"path": str(target)}),
                                    ),
                                )
                                msg = types.SimpleNamespace(content="", tool_calls=[tc])
                            else:
                                msg = types.SimpleNamespace(content="Read done", tool_calls=[])
                            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

                    self.chat = types.SimpleNamespace(completions=_Completions(self))

            reply, _, _ = mini_agent.run_agent_turn(
                [{"role": "user", "content": "read note"}],
                client=_FakeClient(),
                model="fake-model",
                enforce_workspace_jail=False,
                verbose=False,
            )
            self.assertEqual(reply, "Read done")

    def test_p1_guardrails_env_redaction_sensitive_and_turbo_clean(self) -> None:
        from unittest.mock import patch
        import tools

        # #4: AWS_* and DATABASE_URL stripped from subprocess env
        with patch.dict(
            os.environ,
            {
                "AWS_SECRET_ACCESS_KEY": "super-aws-secret",
                "DATABASE_URL": "postgres://user:pass@localhost/db",
                "MY_CUSTOM_CONNECTION_STRING": "Server=x;Password=y",
            },
        ):
            env = tools._sanitized_subprocess_env()
            self.assertNotIn("AWS_SECRET_ACCESS_KEY", env)
            self.assertNotIn("DATABASE_URL", env)
            self.assertNotIn("MY_CUSTOM_CONNECTION_STRING", env)

        # #5: AKIA / github_pat redacted
        redacted = tools.redact_secrets("key=AKIAIOSFODNN7EXAMPLE pat=github_pat_1234567890abcdefghij")
        self.assertNotIn("AKIAIOSFODNN7EXAMPLE", redacted)
        self.assertNotIn("github_pat_1234567890abcdefghij", redacted)

        # #6: .git-credentials / .gitconfig / .config/git / .netrc / *_profile.ps1 protected + git clean -f asks in Turbo
        self.assertTrue(tools.is_sensitive_path(Path.home() / ".git-credentials"))
        self.assertTrue(tools.is_sensitive_path(Path.home() / ".netrc"))
        self.assertTrue(tools.is_high_risk_path(Path.home() / ".gitconfig"))
        self.assertTrue(tools.is_high_risk_path(Path.home() / ".config" / "git" / "config"))
        self.assertTrue(tools.is_high_risk_path(Path.home() / ".docker" / "config.json"))
        self.assertTrue(
            tools.is_high_risk_path(
                Path.home() / "Documents" / "PowerShell" / "Microsoft.VSCode_profile.ps1"
            )
        )
        self.assertTrue(
            tools.is_high_risk_path(
                Path.home() / "Documents" / "PowerShell" / "Microsoft.PowerShellISE_profile.ps1"
            )
        )
        win_docs = tools._get_windows_documents_dir()
        if win_docs is not None:
            self.assertTrue(tools.is_high_risk_path(win_docs / "PowerShell" / "custom.ps1"))
        self.assertIn("git clean -f", tools.TURBO_ASK_COMMAND_LABELS)
        asked: list[str] = []
        err = tools.check_command_safety(
            "git clean -fd",
            turbo_mode=True,
            ask_user_callback=lambda q, opts: (asked.append(q), "拒絕")[1],
        )
        self.assertIsNotNone(err)
        self.assertTrue(asked)

        # #7: Safe mode prompt shows >260 chars and all matched categories
        long_cmd = "rm -rf tmp_dir && " + ("echo padding_text && " * 20) + "git push origin main"
        seen_q: list[str] = []
        tools.check_command_safety(
            long_cmd,
            turbo_mode=False,
            ask_user_callback=lambda q, opts: (seen_q.append(q), "拒絕")[1],
        )
        self.assertTrue(seen_q)
        self.assertIn("git push origin main", seen_q[0])
        self.assertIn("全部命中", seen_q[0])

        # SSRF protection in examples/extensions/web.py blocks loopback, private, IPv6, and hex metadata IPs
        import importlib.util as _ilu
        web_path = Path(mini_agent.__file__).resolve().parent / "examples" / "extensions" / "web.py"
        spec = _ilu.spec_from_file_location("test_web_ssrf_mod", web_path)
        web_mod = _ilu.module_from_spec(spec)
        spec.loader.exec_module(web_mod)
        for bad_url in (
            "http://127.0.0.1:8770/api/state",
            "http://localhost:11434/api/tags",
            "http://192.168.1.1/",
            "http://[::1]:8000/",
            "http://169.254.169.254/latest/meta-data/",
            "http://0xA9FEA9FE/latest/meta-data/",
            "http://100.64.0.1/",
            "http://100.100.100.100/",
        ):
            self.assertIsNotNone(web_mod._validate_http_url(bad_url), f"Expected SSRF block for {bad_url}")


if __name__ == "__main__":
    unittest.main()
