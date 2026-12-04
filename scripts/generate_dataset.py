import json
from pathlib import Path
from typing import Dict, List


OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "test_set_100.jsonl"


TEMPLATES: List[Dict] = [
    {
        "category": "dosing_standard",
        "discharge_note": "Tab Paracetamol 500 mg TDS PC x 3 days, SOS fever above 100.4 F.",
        "expected_abbreviations": ["Tab", "TDS", "PC", "SOS"],
        "must_preserve_numbers": ["500", "3", "100.4"],
        "ambiguous_expected": False,
    },
    {
        "category": "dosing_standard",
        "discharge_note": "Tab Metformin 500 mg BD AC x 30 days. Check fasting sugar before follow-up.",
        "expected_abbreviations": ["Tab", "BD", "AC"],
        "must_preserve_numbers": ["500", "30"],
        "ambiguous_expected": False,
    },
    {
        "category": "dosing_standard",
        "discharge_note": "Tab Atorvastatin 20 mg HS daily x 30 days for T2DM and dyslipidemia.",
        "expected_abbreviations": ["Tab", "HS", "T2DM"],
        "must_preserve_numbers": ["20", "30"],
        "ambiguous_expected": False,
    },
    {
        "category": "dosing_standard",
        "discharge_note": "Cap Pantoprazole 40 mg OD AC empty stomach x 14 days.",
        "expected_abbreviations": ["Cap", "OD", "AC"],
        "must_preserve_numbers": ["40", "14"],
        "ambiguous_expected": False,
    },
    {
        "category": "dosing_standard",
        "discharge_note": "Syp Amoxicillin 250 mg TDS x 5 days for acute throat infection.",
        "expected_abbreviations": ["Syp", "TDS"],
        "must_preserve_numbers": ["250", "5"],
        "ambiguous_expected": False,
    },
    {
        "category": "dosing_standard",
        "discharge_note": "Tab Ondansetron 4 mg SOS nausea or vomiting, max 3 tabs per day.",
        "expected_abbreviations": ["Tab", "SOS"],
        "must_preserve_numbers": ["4", "3"],
        "ambiguous_expected": False,
    },
    {
        "category": "dosing_standard",
        "discharge_note": "Tab Amlodipine 5 mg OD PC daily for HTN. Review after 7 days with BP log.",
        "expected_abbreviations": ["Tab", "OD", "PC", "HTN"],
        "must_preserve_numbers": ["5", "7"],
        "ambiguous_expected": False,
    },
    {
        "category": "dosing_standard",
        "discharge_note": "Tab Cetirizine 10 mg HS x 5 days PRN itching or sneezing.",
        "expected_abbreviations": ["Tab", "HS", "PRN"],
        "must_preserve_numbers": ["10", "5"],
        "ambiguous_expected": False,
    },
    {
        "category": "ambiguous_context",
        "discharge_note": "Gtt Moxifloxacin 0.5% 1 drop OD x 7 days; Tab Azithromycin 500 mg OD x 3 days.",
        "expected_abbreviations": ["Gtt", "OD", "Tab"],
        "must_preserve_numbers": ["0.5", "1", "7", "500", "3"],
        "ambiguous_expected": True,
    },
    {
        "category": "ambiguous_context",
        "discharge_note": "HS dose of insulin adjusted; continue Tab Glimepiride 1 mg OD AC.",
        "expected_abbreviations": ["HS", "Tab", "OD", "AC"],
        "must_preserve_numbers": ["1"],
        "ambiguous_expected": True,
    },
    {
        "category": "high_frequency_acute",
        "discharge_note": "Lubricating eye drops QID x 14 days; report severe eye pain or redness immediately.",
        "expected_abbreviations": ["QID"],
        "must_preserve_numbers": ["14"],
        "ambiguous_expected": False,
    },
    {
        "category": "stat_and_nbm",
        "discharge_note": "Inj Insulin regular STAT if blood glucose greater than 250 mg/dL; NBM after midnight for lab test.",
        "expected_abbreviations": ["Inj", "STAT", "NBM"],
        "must_preserve_numbers": ["250"],
        "ambiguous_expected": False,
    },
]


def build_100_items() -> List[Dict]:
    items: List[Dict] = []
    med_pairs = [
        ("Tab Telmisartan 40 mg", "Tab Metoprolol 25 mg"),
        ("Tab Glimepiride 2 mg", "Tab Sitagliptin 50 mg"),
        ("Cap Rabeprazole 20 mg", "Tab Domperidone 10 mg"),
        ("Tab Levocetirizine 5 mg", "Tab Montelukast 10 mg"),
    ]

    for idx in range(1, 101):
        base = TEMPLATES[(idx - 1) % len(TEMPLATES)]
        note = base["discharge_note"]
        expected_nums = list(base["must_preserve_numbers"])

        # Add structured variation every 4 items while keeping realistic Indian clinical phrasing
        if idx % 4 == 0:
            med_a, med_b = med_pairs[(idx // 4) % len(med_pairs)]
            follow_days = 7 + (idx % 14)
            note = f"{note} Also take {med_a} BD PC and {med_b} HS. Follow up in {follow_days} days."
            if str(follow_days) not in expected_nums:
                expected_nums.append(str(follow_days))

        items.append(
            {
                "id": f"CLIN-{idx:03d}",
                "category": base["category"],
                "discharge_note": note,
                "expected_abbreviations": base["expected_abbreviations"],
                "must_preserve_numbers": expected_nums,
                "ambiguous_expected": base["ambiguous_expected"],
            }
        )
    return items


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    dataset = build_100_items()
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        for row in dataset:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(dataset)} synthetic test cases to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()