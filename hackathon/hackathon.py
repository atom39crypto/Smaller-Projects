import json
import os

CAPACITY = 3
FILE = "participants.json"

if os.path.exists(FILE):
    with(open(FILE, "r") as f):
        data = json.load(f)
else:
    data = {
        "registered": {},
        "waitlist": {}
    }

reg = data.get("reg", {})
waitlist = data.get("waitlist", {})


def save_data():
    data = {
        "reg": reg,
        "waitlist": waitlist
    }

    f = open(FILE, "w")
    json.dump(data, f, indent=4)
    f.close()


def register():
    pid = input("Enter participant ID: ")

    if pid in reg or pid in waitlist:
        print("Participant already registered")

    else:
        name = input("Enter participant name: ")
        dept = input("Enter department: ")
        event = input("Enter event choice: ")

        participant = {
            "name": name,
            "department": dept,
            "event": event
        }

        if len(reg) < CAPACITY:
            reg[pid] = participant
            print("Registration successful!")

        else:
            waitlist[pid] = participant
            print("Event is full. Added to waitlist!")

        save_data()


def cancel():
    pid = input("Enter participant ID to cancel: ")

    if pid in reg:
        del reg[pid]
        print("Registration cancelled")

        if len(waitlist) > 0:
            next_id = next(iter(waitlist))
            reg[next_id] = waitlist.pop(next_id)

            print("Participant", next_id,
                  "promoted from waitlist")

        save_data()

    elif pid in waitlist:
        del waitlist[pid]
        print("Waitlist registration cancelled")
        save_data()

    else:
        print("Participant not found")


def display():
    print("\nConfirmed participants:")
    for pid, details in reg.items():
        print(pid, details)

    print("\nWaitlisted participants:")
    for pid, details in waitlist.items():
        print(pid, details)


def summary():
    departments = {}

    for pid, details in reg.items():
        dept = details["department"]

        if dept not in departments:
            departments[dept] = 0

        departments[dept] += 1

    print("\nDepartment-wise summary:")

    for dept, count in departments.items():
        print("Department:", dept)
        print("Total registrations:", count)
        print("Attendance: Not recorded")


while True:
    print("\n CAMPUS EVENT MANAGEMENT ")
    print("1. Register participant")
    print("2. Cancel registration")
    print("3. Display participants")
    print("4. Department-wise summary")
    print("5. Exit")

    choice = input("Enter your choice: ")

    if choice == "1":
        register()

    elif choice == "2":
        cancel()

    elif choice == "3":
        display()

    elif choice == "4":
        summary()

    elif choice == "5":
        print("Program ended")
        break

    else:
        print("Invalid choice")