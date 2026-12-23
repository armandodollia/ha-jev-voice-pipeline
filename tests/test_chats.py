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
    return chats.ids_from_opening(list(messages), client)


class WhichChat(unittest.TestCase):
    def test_the_first_reply_makes_the_id_certain_and_it_stays(self):
        opening = ids(SYSTEM, user(TASK))
        replied = ids(SYSTEM, user(TASK), said())
        self.assertEqual(len(opening), 1)
        self.assertEqual(replied[1:], opening)
        self.assertEqual(ids(SYSTEM, user(TASK), said(), user("go on"), said("Yes.")), replied)

    def test_the_same_words_with_another_reply_are_another_chat(self):
        call = {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "function": {"name": "t", "arguments": "{}"}}]}
        other_call = {**call, "tool_calls": [{**call["tool_calls"][0], "id": "c2"}]}
        self.assertEqual(len({ids(user(TASK), reply)[0] for reply in (said(), said("No."), call, other_call)}), 4)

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
            self.assertEqual(chats.ids_from_opening(messages, "hermes"), [])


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
