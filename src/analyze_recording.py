
import json
import xml.etree.ElementTree as ET
import matplotlib.pyplot as plt

from config import GROUP_FOLDERS, RAW

# File paths
skeleton_path = RAW / GROUP_FOLDERS["G1A"] / "blazepose/G1A-BP-CTK-R1-Brest-022.json"
annotation_path = RAW / GROUP_FOLDERS["G1A"] / "annotatorA/G1A-CTK-R1-Brest-022.anvil"

# Load BlazePose skeleton
with open(skeleton_path, "r", encoding="utf-8") as file:
    skeleton_data = json.load(file)

# Load annotation
tree = ET.parse(annotation_path)
root = tree.getroot()

# Display annotation information
print("ANNOTATION INFORMATION")
print("=" * 40)

for track in root.findall(".//track"):
    print("\nTrack:", track.get("name"))

    for element in track.findall("el"):
        print("Start:", element.get("start"))
        print("End:", element.get("end"))

        for attribute in element.findall("attribute"):
            print(attribute.get("name"), ":", attribute.text)

# Display skeleton information
positions = skeleton_data["positions"]

print("\nSKELETON INFORMATION")
print("=" * 40)
print("Number of frames:", len(positions))

first_frame = next(iter(positions.values()))

print("First frame joints:", len(first_frame))

# Plot the first frame
x_values = []
y_values = []

for joint, coordinates in first_frame.items():
    x_values.append(coordinates[0])
    y_values.append(coordinates[1])

plt.figure(figsize=(7, 7))
plt.scatter(x_values, y_values)

plt.title("BlazePose - First Frame")
plt.xlabel("X")
plt.ylabel("Y")
plt.gca().invert_yaxis()
plt.grid()

plt.show()
