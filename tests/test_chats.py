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


class WhichChat(unittest.TestCase):
    def test_the_id_stays_the_same_while_the_chat_grows(self):
        start = [SYSTEM, user(TASK)]
        self.assertEqual(chats.id_from_opening(start, "hermes"),
                         chats.id_from_opening(start + [said(), user("go on"), said()], "hermes"))

    def test_another_task_system_prompt_or_client_is_another_chat(self):
        ids = {chats.id_from_opening([SYSTEM, user(TASK)], "hermes"),
               chats.id_from_opening([SYSTEM, user("Another task")], "hermes"),
               chats.id_from_opening([{"role": "system", "content": "You are a helper."}, user(TASK)], "hermes"),
               chats.id_from_opening([SYSTEM, user(TASK)], "laptop")}
        self.assertEqual(len(ids), 4)

    def test_the_id_does_not_show_the_text(self):
        self.assertNotIn("Rust", chats.id_from_opening([user(TASK)], "hermes"))

    def test_text_in_parts_is_the_same_text(self):
        self.assertEqual(chats.id_from_opening([user(TASK)], "a"),
                         chats.id_from_opening([user([{"type": "text", "text": TASK}])], "a"))

    def test_no_id_without_a_user_message(self):
        for messages in ([], [SYSTEM], [user("")], None, ["odd"]):
            self.assertEqual(chats.id_from_opening(messages, "hermes"), "")

    def test_only_a_chat_with_a_reply_goes_on(self):
        self.assertFalse(chats.goes_on([SYSTEM, user(TASK)]))
        self.assertTrue(chats.goes_on([SYSTEM, user(TASK), said(), user("go on")]))
        self.assertFalse(chats.goes_on(None))


class WhichJob(unittest.TestCase):
    def test_a_short_reply_belongs_to_the_task_before_it(self):
        messages = [user(TASK), said(), user("Do it."), said(), user("yes, go on")]
        self.assertEqual(chats.job(messages), (TASK, 0))

    def test_a_long_message_is_a_job_of_its_own(self):
        other = "Now write the documentation for the scheduler and explain each public function in it."
        self.assertEqual(chats.job([user(TASK), said(), user(other)]), (other, 2))

    def test_a_chat_with_only_short_messages_uses_the_last_one(self):
        self.assertEqual(chats.job([user("hi"), said("Hello"), user("how are you")]), ("how are you", 2))

    def test_empty_messages_and_odd_ones_do_not_count(self):
        self.assertEqual(chats.job([user(TASK), said(), user("")]), (TASK, 0))
        self.assertEqual(chats.job(None), ("", 0))
        self.assertEqual(chats.job(["odd", {"role": "user", "content": 5}]), ("", 0))


if __name__ == "__main__":
    unittest.main()
