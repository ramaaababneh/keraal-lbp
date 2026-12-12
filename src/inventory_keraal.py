
import os
from collections import Counter

from config import GROUP_FOLDERS, GROUPS, RAW

REPORT_FILE = "inventory_report.txt"

data_types = {
    ".xml": "Annotation",
    ".mp4": "Video",
    ".avi": "Video",
    ".csv": "Data",
    ".npy": "Skeleton/Data",
    ".json": "Skeleton/Annotation",
    ".txt": "Documentation",
}

def inspect_folder(path, report):
    for root, dirs, files in os.walk(path):
        level = root.replace(path, "").count(os.sep)
        indent = "    " * level

        report.append(f"{indent}{os.path.basename(root)}/")
        report.append(f"{indent}    Files: {len(files)}")

        if files:
            extensions = Counter(
                os.path.splitext(file)[1].lower()
                for file in files
            )

            for ext, count in extensions.items():
                report.append(
                    f"{indent}    {ext or '[no extension]'}: {count}"
                )

            report.append(f"{indent}    Examples:")
            for file in files[:5]:
                report.append(f"{indent}        {file}")

def main():
    report = []

    if not RAW.exists():
        print(f"Folder not found: {RAW}")
        return

    report.append("KERAAL DATASET INVENTORY")
    report.append("=" * 50)

    for group in GROUPS:
        inspect_folder(str(RAW / GROUP_FOLDERS[group]), report)

    report_text = "\n".join(report)

    print(report_text)

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write(report_text)

    print(f"\nReport saved to: {REPORT_FILE}")

if __name__ == "__main__":
    main()
