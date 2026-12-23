"""What a chat's messages say: which chat it is, and which job a short reply belongs to."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import chats

SYSTEM = {"role": "system", "content": "You are an assistant."}
TASK = "Port the scheduler to Rust, keep the public API as it is and make every test in tests/sched pass."


def user(text):
    return {"role": "user", "content": text}


def said(text="Done."):
    return {"role": "assistant", "content": text}


def ids(*messages, client="hermes"):
    return chats.ids(list(messages), client)


class WhichChat(unittest.TestCase):
    def test_a_chat_that_grows_keeps_its_earlier_ids(self):
        chat = [SYSTEM, user(TASK), said(), user("go on"), said("Yes.")]
        found = [ids(*chat[:length]) for length in range(2, 6)]
        self.assertEqual([len(one) for one in found], [1, 2, 3, 4])
        for before, after in zip(found, found[1:]):
            self.assertEqual(after[1:], before)

    def test_more_steps_of_the_same_reply_are_the_same_point(self):
        self.assertEqual(ids(user(TASK), said(), {"role": "tool", "content": "x"}, said("More.")), ids(user(TASK), said()))

    def test_chats_with_the_same_start_are_apart_once_they_differ(self):
        one, other = (ids(user("Wait for the task."), said("OK"), user(text)) for text in (TASK, "Another task"))
        self.assertNotEqual(one[0], other[0])
        self.assertEqual(one[1:], other[1:])

    def test_the_same_words_with_another_reply_are_another_chat(self):
        call = {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "function": {"name": "t", "arguments": "{}"}}]}
        other_id = {**call, "tool_calls": [{**call["tool_calls"][0], "id": "c2"}]}
        other_command = {**call, "tool_calls": [{"id": "c1", "function": {"name": "t", "arguments": '{"command": "ls"}'}}]}
        self.assertEqual(len({ids(user(TASK), reply)[0] for reply in (said(), said("No."), call, other_id, other_command)}), 5)

    def test_another_task_system_prompt_or_client_is_another_chat(self):
        helper = {"role": "system", "content": "You are a helper."}
        self.assertEqual(len({ids(SYSTEM, user(TASK))[0], ids(SYSTEM, user("Another task"))[0], ids(helper, user(TASK))[0],
                              ids(SYSTEM, user(TASK), client="laptop")[0]}), 4)

    def test_the_id_does_not_show_the_text(self):
        self.assertNotIn("Rust", ids(user(TASK))[0])

    def test_text_in_parts_is_the_same_text(self):
        for content in ([{"type": "text", "text": TASK}], [{"type": "input_text", "text": TASK}], [TASK]):
            self.assertEqual(ids(user(TASK)), ids(user(content)), content)

    def test_no_id_without_a_user_message(self):
        for messages in ([], [SYSTEM], [user("")], None, ["odd"], {"role": "user"}):
            self.assertEqual(chats.ids(messages, "hermes"), [])

    def test_a_chat_is_new_until_it_has_a_reply(self):
        self.assertFalse(chats.has_reply([SYSTEM, user("Context"), user(TASK)]))
        self.assertFalse(chats.has_reply([said("Hello, what can I do?"), user(TASK)]))
        self.assertTrue(chats.has_reply([user(TASK), said()]))
        self.assertFalse(chats.has_reply(None))


class WhichJob(unittest.TestCase):
    def test_a_short_reply_belongs_to_the_task_before_it(self):
        messages = [user(TASK), said(), user("Do it."), said(), user("yes, go on")]
        self.assertEqual(chats.job(messages), (TASK, 0))

    def test_a_long_message_is_a_job_of_its_own(self):
        other = "Now write the documentation for the scheduler and explain each public function in it."
        self.assertEqual(chats.job([user(TASK), said(), user(other)]), (other, 2))

    def test_a_chat_with_only_short_messages_is_one_job(self):
        self.assertEqual(chats.job([user("Fix the tests"), said(), user("still failing")]), ("Fix the tests", 0))

    def test_empty_messages_and_odd_ones_do_not_count(self):
        self.assertEqual(chats.job([user(TASK), said(), user("")]), (TASK, 0))
        self.assertEqual(chats.job(None), ("", 0))
        self.assertEqual(chats.job(["odd", {"role": "user", "content": 5}]), ("", 0))


if __name__ == "__main__":
    unittest.main()
