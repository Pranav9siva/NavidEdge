"""Unit tests for multi-source normalization and edge cases."""

from __future__ import annotations

import unittest

from src.matching.normalize import (
    canonical_first_name,
    normalize_address,
    normalize_dob,
    normalize_member_id,
    normalize_phone,
    normalize_record,
    soundex,
)


class TestNormalization(unittest.TestCase):
    def test_source_specific_dobs(self) -> None:
        self.assertEqual(normalize_dob("1985-04-09", "ehr_hospital"), "1985-04-09")
        self.assertEqual(normalize_dob("04/09/1985", "claims_payer"), "1985-04-09")
        self.assertEqual(normalize_dob("09-Apr-1985", "pharmacy_rx"), "1985-04-09")
        self.assertEqual(normalize_dob("09/04/1985", "clinic_portal"), "1985-04-09")
        self.assertEqual(normalize_dob("1985/04/09", "telehealth_v5"), "1985-04-09")

    def test_nicknames_and_soundex(self) -> None:
        self.assertEqual(canonical_first_name("Bill"), "william")
        self.assertEqual(canonical_first_name("Billy"), "william")
        self.assertEqual(canonical_first_name("Peggy"), "margaret")
        self.assertEqual(soundex("Smith"), soundex("Smyth"))
        self.assertEqual(soundex("Smith"), "S530")

    def test_phone_address_and_member_id(self) -> None:
        self.assertEqual(normalize_phone("+1 (555) 234-5678"), "5552345678")
        self.assertEqual(normalize_address("742 Evergreen Terrace, Apt. 4"), "742 evergreen ter apt 4")
        self.assertEqual(normalize_member_id("MEM-48291042"), ("MEM48291042", "1042"))
        self.assertEqual(normalize_member_id("****1042"), ("", "1042"))

    def test_claims_raw_name_fallback(self) -> None:
        rec = {
            "record_id": "R1",
            "source_system": "claims_payer",
            "raw_name": "GARCIA, ELIZABETH M",
            "dob": "07/14/1990",
            "gender": "Female",
        }
        norm = normalize_record(rec)
        self.assertEqual(norm["first_norm"], "elizabeth")
        self.assertEqual(norm["last_norm"], "garcia")
        self.assertEqual(norm["middle_initial"], "m")
        self.assertEqual(norm["dob_iso"], "1990-07-14")
        self.assertEqual(norm["gender_norm"], "F")

    def test_fifth_source_email_normalization(self) -> None:
        rec = {
            "record_id": "R5",
            "source_system": "telehealth_v5",
            "first_name": "Kate",
            "last_name": "Miller",
            "dob": "1992/11/03",
            "email": "  Kate.Miller92@Example.ORG ",
        }
        norm = normalize_record(rec)
        self.assertEqual(norm["first_canonical"], "katherine")
        self.assertEqual(norm["dob_iso"], "1992-11-03")
        self.assertEqual(norm["email_norm"], "kate.miller92@example.org")

    def test_record_date_normalization(self) -> None:
        rec = {
            "record_id": "R6",
            "source_system": "pharmacy_rx",
            "first_name": "Bill",
            "last_name": "Smith",
            "dob": "12-Jan-1980",
            "record_date": "05-Mar-2025",
        }
        norm = normalize_record(rec)
        self.assertEqual(norm["dob_iso"], "1980-01-12")
        self.assertEqual(norm["record_date_iso"], "2025-03-05")


if __name__ == "__main__":
    unittest.main()
