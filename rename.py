import os

# Mapping based on: jan25=Q3, numbered files 1=Q3 FY2025 onwards
# Indian FY convention: concall month maps to quarter of results


RENAME_MAP = {
    # Manorama - month based
    "manoramajan25.pdf":  "MANORAMA_Q3_2025.pdf",
    "manoramamay25.pdf":  "MANORAMA_Q4_2025.pdf",
    "manoramanov25.pdf":  "MANORAMA_Q2_2026.pdf",
    "manoramajan26.pdf":  "MANORAMA_Q3_2026.pdf",

    # Privi - numbered, 1=Q3 FY2025
    "privi1.pdf":         "PRIVI_Q3_2025.pdf",
    "privi2.pdf":         "PRIVI_Q4_2025.pdf",
    "privi3.pdf":         "PRIVI_Q1_2026.pdf",
    "privi4.pdf":         "PRIVI_Q2_2026.pdf",
    "privi5.pdf":         "PRIVI_Q3_2026.pdf",

    # Marks - numbered, 1=Q3 FY2025
    "marks1.pdf":         "MARKS_Q3_2025.pdf",
    "marks2.pdf":         "MARKS_Q4_2025.pdf",
    "marks3.pdf":         "MARKS_Q1_2026.pdf",
    "marks4.pdf":         "MARKS_Q2_2026.pdf",
    "marks5.pdf":         "MARKS_Q3_2026.pdf",
}

def rename_files(pdf_dir="."):
    renamed, skipped = 0, 0
    for old_name, new_name in RENAME_MAP.items():
        old_path = os.path.join(pdf_dir, old_name)
        new_path = os.path.join(pdf_dir, new_name)
        if os.path.exists(old_path):
            os.rename(old_path, new_path)
            print(f"  {old_name} → {new_name}")
            renamed += 1
        else:
            print(f"  MISSING: {old_name}")
            skipped += 1
    print(f"\nDone. Renamed: {renamed} | Missing: {skipped}")

if __name__ == "__main__":
    rename_files("/home/pasha/code/Concall_analysis/conalls")  # point to your pdf folder