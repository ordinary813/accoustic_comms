import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from inputs import parse_inputs, read_inputs_file, validate_records, InputsError  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class InputsFile(unittest.TestCase):
    def test_repository_inputs(self):
        recs = read_inputs_file(os.path.join(REPO, "inputs.tsv"))
        self.assertEqual([r[0] for r in recs], ["HELLO", "PROJECT7", "SHORT", "OK", "MIXED_CASE", "SENSOR",
                                                "TELEMETRY", "LONG_TEXT", "RANDOM_800", "NUMERIC"])
        d = dict(recs)
        self.assertEqual(d["HELLO"], "HELLO WORLD")
        self.assertEqual(d["OK"], "OK")
        self.assertEqual(d["NUMERIC"], "0123456789")
        self.assertEqual(d["MIXED_CASE"], "The signal was received successfully.")
        self.assertEqual(d["TELEMETRY"], "Battery: 87%, Signal: -12 dB, Status: OK")
        self.assertEqual(len(d["RANDOM_800"]), 800)
        self.assertTrue(d["RANDOM_800"].startswith("'F@!\\aDT<oH!9D5/7FwtpN'h6~zX#]"))
        self.assertTrue(d["RANDOM_800"].endswith('G5_A0z=h"Ax[% ['))

    def test_split_at_first_tab_only_and_keep_spaces(self):
        self.assertEqual(parse_inputs("A\t  two  spaces  \n"), [("A", "  two  spaces  ")])
        with self.assertRaises(InputsError):    # a second tab would be part of the message, and tab is unsupported
            parse_inputs("A\tx\ty\n")

    def test_line_endings_and_blank_lines(self):
        self.assertEqual(parse_inputs("A\tone\r\nB\ttwo\r\n\r\n"), [("A", "one"), ("B", "two")])
        self.assertEqual(parse_inputs("\ufeffA\tone"), [("A", "one")])

    def test_any_number_of_records(self):
        text = "".join(f"M{i}\tmessage {i}\n" for i in range(37))
        self.assertEqual(len(parse_inputs(text)), 37)
        self.assertEqual(len(parse_inputs("ONLY\tx")), 1)

    def test_malformed(self):
        for text, why in (("NOTAB message\n", "no tab"), ("A\tx\nA\ty\n", "duplicate"), ("\tx\n", "empty ID"),
                          ("A\t\n", "empty message"), ("A B\tx\n", "space in ID"), ("A\tcaf\u00e9\n", "non-ASCII"),
                          ("", "no records")):
            with self.assertRaises(InputsError, msg=why):
                parse_inputs(text)

    def test_list_api(self):
        self.assertEqual(validate_records([("X", "hi")]), [("X", "hi")])
        with self.assertRaises(InputsError):
            validate_records([("X", "hi"), ("X", "ho")])

    def test_file_not_utf8(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "bad.tsv")
            with open(p, "wb") as f:
                f.write(b"A\t\xff\xfe\n")
            with self.assertRaises(InputsError):
                read_inputs_file(p)


if __name__ == "__main__":
    unittest.main()
