"""
Phase 1 - Data Engineering: Synthetic Dataset Generator
========================================================
Generates training data for fine-tuning an LLM on JSON extraction.
Each example pairs an unstructured text input with a structured JSON output,
wrapped in the ChatML conversational format.

This is a deterministic pipeline -- no API calls, no external dependencies.
"""

import json
import random
from pathlib import Path

# ---------------------------------------------------------------------------
# Seed for reproducibility -- a core data-engineering practice.
# Anyone who runs this script gets the exact same dataset.
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
random.seed(RANDOM_SEED)

OUTPUT_PATH = Path("data/training_data.jsonl")
NUM_EXAMPLES = 500

# ---------------------------------------------------------------------------
# SECTION 1: Raw "vocabulary" pools
# ---------------------------------------------------------------------------
# These pools are the building blocks. The script samples from them randomly
# to compose thousands of unique combinations, the same way a real pipeline
# might pull from a database or API.

FIRST_NAMES = [
    "James", "Maria", "Robert", "Linda", "David", "Sarah", "Michael", "Jennifer",
    "William", "Patricia", "Richard", "Elizabeth", "Joseph", "Barbara", "Thomas",
    "Susan", "Christopher", "Jessica", "Daniel", "Karen", "Ahmed", "Fatima",
    "Wei", "Yuki", "Carlos", "Priya", "Omar", "Aisha", "Liam", "Sophia",
]

LAST_NAMES = [
    "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller",
    "Davis", "Rodriguez", "Martinez", "Anderson", "Taylor", "Thomas", "Moore",
    "Jackson", "Martin", "Lee", "Thompson", "White", "Harris", "Clark",
    "Lewis", "Robinson", "Walker", "Young", "Allen", "King", "Wright",
    "Chen", "Patel",
]

DEPARTMENTS = [
    "Engineering", "Marketing", "Sales", "Human Resources", "Finance",
    "Operations", "Legal", "Customer Support", "Product", "Design",
    "IT", "Research", "Data Science", "Security", "QA",
]

EMPLOYEE_IDS = [f"EMP-{i:04d}" for i in range(1000, 1300)]

# ---------------------------------------------------------------------------
# SECTION 2: Template-based generators
# ---------------------------------------------------------------------------
# Each generator function produces ONE (text, json_dict) pair for a specific
# domain. Templates contain {placeholders} that get filled with random values.
# This is the "transform" stage of an ETL pipeline.

# ---- Category 1: HR / PTO Requests ----

def generate_pto_request() -> tuple[str, dict]:
    first, last = random.choice(FIRST_NAMES), random.choice(LAST_NAMES)
    dept = random.choice(DEPARTMENTS)
    emp_id = random.choice(EMPLOYEE_IDS)
    days = random.randint(1, 14)
    month = random.choice(["January", "February", "March", "April", "May",
                           "June", "July", "August", "September", "October",
                           "November", "December"])
    day = random.randint(1, 28)
    year = random.choice([2025, 2026])
    reason = random.choice([
        "family vacation", "personal matters", "medical appointment",
        "wedding attendance", "home renovation", "mental health break",
        "travel plans", "child care needs", "religious observance",
    ])

    templates = [
        f"{first} {last} (ID: {emp_id}) from {dept} is requesting {days} days of PTO starting {month} {day}, {year} for {reason}.",
        f"PTO request submitted by {first} {last}, employee {emp_id}, department: {dept}. Requesting {days} day(s) off beginning {month} {day}, {year}. Reason: {reason}.",
        f"Hi, I'm {first} {last} from the {dept} team (#{emp_id}). I'd like to take {days} days off starting {month} {day}, {year} due to {reason}. Please approve.",
        f"Employee {first} {last} ({emp_id}), currently in {dept}, has submitted a leave request for {days} days beginning {month} {day} {year}. The stated reason is {reason}.",
    ]

    text = random.choice(templates)
    start_date = f"{year}-{list(('January','February','March','April','May','June','July','August','September','October','November','December')).index(month)+1:02d}-{day:02d}"
    structured = {
        "request_type": "PTO",
        "employee_name": f"{first} {last}",
        "employee_id": emp_id,
        "department": dept,
        "days_requested": days,
        "start_date": start_date,
        "reason": reason,
    }
    return text, structured


def generate_pto_request_partial() -> tuple[str, dict]:
    """PTO requests with missing fields -- teaches the model to output null."""
    first, last = random.choice(FIRST_NAMES), random.choice(LAST_NAMES)
    dept = random.choice(DEPARTMENTS)
    days = random.randint(1, 14)
    month = random.choice(["January", "February", "March", "April", "May",
                           "June", "July", "August", "September", "October",
                           "November", "December"])
    day = random.randint(1, 28)
    year = random.choice([2025, 2026])
    reason = random.choice([
        "family vacation", "personal matters", "medical appointment",
        "wedding attendance", "home renovation", "mental health break",
    ])
    start_date = f"{year}-{list(('January','February','March','April','May','June','July','August','September','October','November','December')).index(month)+1:02d}-{day:02d}"

    variant = random.choice(["no_id", "no_reason", "no_id_no_reason", "no_dept"])

    if variant == "no_id":
        templates = [
            f"{first} {last} from {dept} is requesting {days} days of PTO starting {month} {day}, {year} for {reason}.",
            f"Hi, I'm {first} {last} from the {dept} team. I'd like to take {days} days off starting {month} {day}, {year} due to {reason}.",
        ]
        structured = {
            "request_type": "PTO", "employee_name": f"{first} {last}",
            "employee_id": None, "department": dept,
            "days_requested": days, "start_date": start_date, "reason": reason,
        }
    elif variant == "no_reason":
        emp_id = random.choice(EMPLOYEE_IDS)
        templates = [
            f"{first} {last} ({emp_id}) from {dept} is requesting {days} days of PTO starting {month} {day}, {year}.",
            f"PTO request: {first} {last}, employee {emp_id}, {dept}. Requesting {days} days off beginning {month} {day}, {year}.",
        ]
        structured = {
            "request_type": "PTO", "employee_name": f"{first} {last}",
            "employee_id": emp_id, "department": dept,
            "days_requested": days, "start_date": start_date, "reason": None,
        }
    elif variant == "no_id_no_reason":
        templates = [
            f"{first} {last} from {dept} needs {days} days off starting {month} {day}, {year}.",
            f"PTO request from {first} {last} in {dept}: {days} days starting {month} {day} {year}.",
        ]
        structured = {
            "request_type": "PTO", "employee_name": f"{first} {last}",
            "employee_id": None, "department": dept,
            "days_requested": days, "start_date": start_date, "reason": None,
        }
    else:  # no_dept
        emp_id = random.choice(EMPLOYEE_IDS)
        templates = [
            f"{first} {last} ({emp_id}) is requesting {days} days of PTO starting {month} {day}, {year} for {reason}.",
            f"Employee {first} {last} (ID: {emp_id}) needs {days} days off from {month} {day}, {year}. Reason: {reason}.",
        ]
        structured = {
            "request_type": "PTO", "employee_name": f"{first} {last}",
            "employee_id": emp_id, "department": None,
            "days_requested": days, "start_date": start_date, "reason": reason,
        }

    return random.choice(templates), structured


# ---- Category 2: IT Support Tickets ----

IT_ISSUES = [
    ("laptop won't boot", "Hardware", "High"),
    ("email not syncing", "Software", "Medium"),
    ("VPN connection drops", "Network", "High"),
    ("need software installation", "Software", "Low"),
    ("printer not working", "Hardware", "Low"),
    ("account locked out", "Access", "High"),
    ("slow internet connection", "Network", "Medium"),
    ("monitor flickering", "Hardware", "Medium"),
    ("cannot access shared drive", "Access", "Medium"),
    ("keyboard keys sticking", "Hardware", "Low"),
    ("Outlook keeps crashing", "Software", "Medium"),
    ("need admin privileges", "Access", "High"),
    ("Wi-Fi not connecting", "Network", "High"),
    ("webcam not detected", "Hardware", "Low"),
    ("two-factor auth not working", "Access", "High"),
]


def generate_it_ticket() -> tuple[str, dict]:
    first, last = random.choice(FIRST_NAMES), random.choice(LAST_NAMES)
    dept = random.choice(DEPARTMENTS)
    emp_id = random.choice(EMPLOYEE_IDS)
    issue, category, priority = random.choice(IT_ISSUES)
    ticket_id = f"TKT-{random.randint(10000, 99999)}"

    templates = [
        f"IT Ticket {ticket_id}: {first} {last} ({emp_id}) from {dept} reports: \"{issue}\". This has been affecting their work since this morning.",
        f"New support ticket {ticket_id} filed by {first} {last} (ID: {emp_id}, Dept: {dept}). Issue: {issue}. Employee says this is urgent.",
        f"Ticket #{ticket_id} - Employee {first} {last} from {dept} ({emp_id}) is experiencing an issue: {issue}. They need help as soon as possible.",
        f"{first} {last} ({emp_id}), {dept} department, opened ticket {ticket_id} regarding: {issue}. This started yesterday and is still unresolved.",
    ]

    text = random.choice(templates)
    structured = {
        "request_type": "IT_Support",
        "ticket_id": ticket_id,
        "employee_name": f"{first} {last}",
        "employee_id": emp_id,
        "department": dept,
        "issue_description": issue,
        "category": category,
        "priority": priority,
    }
    return text, structured


def generate_it_ticket_partial() -> tuple[str, dict]:
    """IT tickets with missing fields."""
    first, last = random.choice(FIRST_NAMES), random.choice(LAST_NAMES)
    dept = random.choice(DEPARTMENTS)
    issue, category, priority = random.choice(IT_ISSUES)

    variant = random.choice(["no_emp_id", "no_ticket_id", "no_dept", "no_emp_id_no_dept"])

    if variant == "no_emp_id":
        ticket_id = f"TKT-{random.randint(10000, 99999)}"
        templates = [
            f"IT Ticket {ticket_id}: {first} {last} from {dept} reports: \"{issue}\".",
            f"Ticket #{ticket_id} - {first} {last} in {dept} is experiencing: {issue}. Needs help ASAP.",
        ]
        structured = {
            "request_type": "IT_Support", "ticket_id": ticket_id,
            "employee_name": f"{first} {last}", "employee_id": None,
            "department": dept, "issue_description": issue,
            "category": category, "priority": priority,
        }
    elif variant == "no_ticket_id":
        emp_id = random.choice(EMPLOYEE_IDS)
        templates = [
            f"{first} {last} ({emp_id}) from {dept} reported an issue: {issue}. This started today.",
            f"Support request from {first} {last} (ID: {emp_id}, {dept}): {issue}. Please help.",
        ]
        structured = {
            "request_type": "IT_Support", "ticket_id": None,
            "employee_name": f"{first} {last}", "employee_id": emp_id,
            "department": dept, "issue_description": issue,
            "category": category, "priority": priority,
        }
    elif variant == "no_dept":
        emp_id = random.choice(EMPLOYEE_IDS)
        ticket_id = f"TKT-{random.randint(10000, 99999)}"
        templates = [
            f"Ticket {ticket_id}: {first} {last} ({emp_id}) reports \"{issue}\".",
            f"IT support ticket {ticket_id} from {first} {last} (employee {emp_id}): {issue}.",
        ]
        structured = {
            "request_type": "IT_Support", "ticket_id": ticket_id,
            "employee_name": f"{first} {last}", "employee_id": emp_id,
            "department": None, "issue_description": issue,
            "category": category, "priority": priority,
        }
    else:  # no_emp_id_no_dept
        ticket_id = f"TKT-{random.randint(10000, 99999)}"
        templates = [
            f"Ticket {ticket_id}: {first} {last} is experiencing: {issue}.",
            f"Support ticket {ticket_id} filed by {first} {last} regarding: {issue}. Urgent.",
        ]
        structured = {
            "request_type": "IT_Support", "ticket_id": ticket_id,
            "employee_name": f"{first} {last}", "employee_id": None,
            "department": None, "issue_description": issue,
            "category": category, "priority": priority,
        }

    return random.choice(templates), structured


# ---- Category 3: Expense Reports ----

EXPENSE_ITEMS = [
    ("client dinner", "Meals", 85.50, 250.00),
    ("flight to NYC", "Travel", 200.00, 800.00),
    ("hotel stay", "Travel", 120.00, 450.00),
    ("office supplies", "Supplies", 15.00, 120.00),
    ("conference registration", "Training", 100.00, 1500.00),
    ("taxi to airport", "Travel", 25.00, 90.00),
    ("team lunch", "Meals", 50.00, 200.00),
    ("software license", "Software", 30.00, 500.00),
    ("books for training", "Training", 20.00, 80.00),
    ("parking fees", "Travel", 10.00, 50.00),
]


def generate_expense_report() -> tuple[str, dict]:
    first, last = random.choice(FIRST_NAMES), random.choice(LAST_NAMES)
    dept = random.choice(DEPARTMENTS)
    emp_id = random.choice(EMPLOYEE_IDS)
    item_desc, category, low, high = random.choice(EXPENSE_ITEMS)
    amount = round(random.uniform(low, high), 2)
    month = random.choice(["January", "February", "March", "April", "May",
                           "June", "July", "August", "September", "October",
                           "November", "December"])
    day = random.randint(1, 28)
    year = random.choice([2025, 2026])
    currency = "USD"

    templates = [
        f"{first} {last} ({emp_id}) from {dept} submitted an expense report for ${amount:.2f} on {month} {day}, {year}. Description: {item_desc}.",
        f"Expense claim by {first} {last}, ID {emp_id}, {dept}: {item_desc} totaling ${amount:.2f}, dated {month} {day} {year}.",
        f"Employee {emp_id} ({first} {last}, {dept}) is requesting reimbursement of ${amount:.2f} for {item_desc} incurred on {month} {day}, {year}.",
        f"Hi, this is {first} {last} from {dept} (employee {emp_id}). I need to expense ${amount:.2f} for a {item_desc} on {month} {day}, {year}. Receipt attached.",
    ]

    text = random.choice(templates)
    date_str = f"{year}-{list(('January','February','March','April','May','June','July','August','September','October','November','December')).index(month)+1:02d}-{day:02d}"
    structured = {
        "request_type": "Expense",
        "employee_name": f"{first} {last}",
        "employee_id": emp_id,
        "department": dept,
        "amount": amount,
        "currency": currency,
        "expense_category": category,
        "description": item_desc,
        "date": date_str,
    }
    return text, structured


def generate_expense_report_partial() -> tuple[str, dict]:
    """Expense reports with missing fields."""
    first, last = random.choice(FIRST_NAMES), random.choice(LAST_NAMES)
    item_desc, category, low, high = random.choice(EXPENSE_ITEMS)
    amount = round(random.uniform(low, high), 2)

    variant = random.choice(["no_id_no_dept", "no_date", "no_id", "no_dept"])

    if variant == "no_id_no_dept":
        month = random.choice(["January", "February", "March", "April", "May", "June"])
        day = random.randint(1, 28)
        year = random.choice([2025, 2026])
        date_str = f"{year}-{list(('January','February','March','April','May','June')).index(month)+1:02d}-{day:02d}"
        templates = [
            f"{first} {last} submitted an expense of ${amount:.2f} for {item_desc} on {month} {day}, {year}.",
            f"Expense claim from {first} {last}: {item_desc}, ${amount:.2f}, dated {month} {day} {year}.",
        ]
        structured = {
            "request_type": "Expense", "employee_name": f"{first} {last}",
            "employee_id": None, "department": None,
            "amount": amount, "currency": "USD",
            "expense_category": category, "description": item_desc, "date": date_str,
        }
    elif variant == "no_date":
        emp_id = random.choice(EMPLOYEE_IDS)
        dept = random.choice(DEPARTMENTS)
        templates = [
            f"{first} {last} ({emp_id}) from {dept} is requesting reimbursement of ${amount:.2f} for {item_desc}.",
            f"Expense from {first} {last} (ID: {emp_id}, {dept}): ${amount:.2f} for {item_desc}. Receipt attached.",
        ]
        structured = {
            "request_type": "Expense", "employee_name": f"{first} {last}",
            "employee_id": emp_id, "department": dept,
            "amount": amount, "currency": "USD",
            "expense_category": category, "description": item_desc, "date": None,
        }
    elif variant == "no_id":
        dept = random.choice(DEPARTMENTS)
        month = random.choice(["July", "August", "September", "October"])
        day = random.randint(1, 28)
        year = 2026
        date_str = f"{year}-{list(('July','August','September','October')).index(month)+7:02d}-{day:02d}"
        templates = [
            f"{first} {last} from {dept} needs to expense ${amount:.2f} for {item_desc} on {month} {day}, {year}.",
            f"Expense report: {first} {last}, {dept} department. ${amount:.2f} for {item_desc}, {month} {day} {year}.",
        ]
        structured = {
            "request_type": "Expense", "employee_name": f"{first} {last}",
            "employee_id": None, "department": dept,
            "amount": amount, "currency": "USD",
            "expense_category": category, "description": item_desc, "date": date_str,
        }
    else:  # no_dept
        emp_id = random.choice(EMPLOYEE_IDS)
        month = random.choice(["January", "February", "March"])
        day = random.randint(1, 28)
        year = 2026
        date_str = f"{year}-{list(('January','February','March')).index(month)+1:02d}-{day:02d}"
        templates = [
            f"{first} {last} (employee {emp_id}) spent ${amount:.2f} on {item_desc} on {month} {day}, {year}.",
            f"Reimbursement request from {first} {last} ({emp_id}): ${amount:.2f} for {item_desc}, dated {month} {day} {year}.",
        ]
        structured = {
            "request_type": "Expense", "employee_name": f"{first} {last}",
            "employee_id": emp_id, "department": None,
            "amount": amount, "currency": "USD",
            "expense_category": category, "description": item_desc, "date": date_str,
        }

    return random.choice(templates), structured


# ---- Category 4: New Hire Onboarding ----

ROLES = [
    "Software Engineer", "Data Analyst", "Product Manager", "UX Designer",
    "DevOps Engineer", "QA Tester", "Marketing Specialist", "Sales Rep",
    "Technical Writer", "Security Analyst", "Business Analyst", "Recruiter",
    "Accountant", "Project Manager", "System Administrator",
]


def generate_onboarding() -> tuple[str, dict]:
    first, last = random.choice(FIRST_NAMES), random.choice(LAST_NAMES)
    dept = random.choice(DEPARTMENTS)
    emp_id = random.choice(EMPLOYEE_IDS)
    role = random.choice(ROLES)
    manager_first, manager_last = random.choice(FIRST_NAMES), random.choice(LAST_NAMES)
    month = random.choice(["January", "February", "March", "April", "May",
                           "June", "July", "August", "September"])
    day = random.randint(1, 28)
    year = 2026
    work_type = random.choice(["remote", "hybrid", "on-site"])

    templates = [
        f"New hire alert: {first} {last} ({emp_id}) is joining the {dept} team as a {role} on {month} {day}, {year}. Their manager will be {manager_first} {manager_last}. Work arrangement: {work_type}.",
        f"Onboarding request for {first} {last} (ID: {emp_id}). Start date: {month} {day}, {year}. Role: {role} in {dept}. Reporting to: {manager_first} {manager_last}. This will be a {work_type} position.",
        f"Please set up accounts for new employee {first} {last}, employee ID {emp_id}. They start {month} {day} {year} as a {role} in {dept}, reporting to {manager_first} {manager_last}. They'll be working {work_type}.",
        f"HR notice: {first} {last} has been assigned ID {emp_id} and will join {dept} on {month} {day}, {year} as {role}. Manager: {manager_first} {manager_last}. Arrangement: {work_type}.",
    ]

    text = random.choice(templates)
    start_date = f"{year}-{list(('January','February','March','April','May','June','July','August','September')).index(month)+1:02d}-{day:02d}"
    structured = {
        "request_type": "Onboarding",
        "employee_name": f"{first} {last}",
        "employee_id": emp_id,
        "department": dept,
        "role": role,
        "start_date": start_date,
        "manager": f"{manager_first} {manager_last}",
        "work_arrangement": work_type,
    }
    return text, structured


def generate_onboarding_partial() -> tuple[str, dict]:
    """Onboarding requests with missing fields."""
    first, last = random.choice(FIRST_NAMES), random.choice(LAST_NAMES)
    dept = random.choice(DEPARTMENTS)
    role = random.choice(ROLES)
    month = random.choice(["January", "February", "March", "April", "May",
                           "June", "July", "August", "September"])
    day = random.randint(1, 28)
    year = 2026
    start_date = f"{year}-{list(('January','February','March','April','May','June','July','August','September')).index(month)+1:02d}-{day:02d}"

    variant = random.choice(["no_id_no_manager", "no_work_type", "no_manager", "no_id"])

    if variant == "no_id_no_manager":
        work_type = random.choice(["remote", "hybrid", "on-site"])
        templates = [
            f"New hire {first} {last} is joining {dept} as a {role} on {month} {day}, {year}. They'll be working {work_type}.",
            f"Please onboard {first} {last}, starting {month} {day} {year} in {dept} as {role}. Work arrangement: {work_type}.",
        ]
        structured = {
            "request_type": "Onboarding", "employee_name": f"{first} {last}",
            "employee_id": None, "department": dept, "role": role,
            "start_date": start_date, "manager": None, "work_arrangement": work_type,
        }
    elif variant == "no_work_type":
        emp_id = random.choice(EMPLOYEE_IDS)
        manager_first, manager_last = random.choice(FIRST_NAMES), random.choice(LAST_NAMES)
        templates = [
            f"Onboarding: {first} {last} ({emp_id}) joining {dept} as {role} on {month} {day}, {year}. Manager: {manager_first} {manager_last}.",
            f"New employee {first} {last} (ID: {emp_id}) starts {month} {day} {year} in {dept} as a {role}. Reports to {manager_first} {manager_last}.",
        ]
        structured = {
            "request_type": "Onboarding", "employee_name": f"{first} {last}",
            "employee_id": emp_id, "department": dept, "role": role,
            "start_date": start_date, "manager": f"{manager_first} {manager_last}",
            "work_arrangement": None,
        }
    elif variant == "no_manager":
        emp_id = random.choice(EMPLOYEE_IDS)
        work_type = random.choice(["remote", "hybrid", "on-site"])
        templates = [
            f"Set up accounts for {first} {last} ({emp_id}), joining {dept} as {role} on {month} {day}, {year}. Position is {work_type}.",
            f"New hire: {first} {last} (employee {emp_id}), {role} in {dept}, starting {month} {day} {year}. {work_type} arrangement.",
        ]
        structured = {
            "request_type": "Onboarding", "employee_name": f"{first} {last}",
            "employee_id": emp_id, "department": dept, "role": role,
            "start_date": start_date, "manager": None, "work_arrangement": work_type,
        }
    else:  # no_id
        manager_first, manager_last = random.choice(FIRST_NAMES), random.choice(LAST_NAMES)
        work_type = random.choice(["remote", "hybrid", "on-site"])
        templates = [
            f"{first} {last} will join the {dept} team as a {role} on {month} {day}, {year}. Manager: {manager_first} {manager_last}. Arrangement: {work_type}.",
            f"Onboarding request for {first} {last}. Role: {role} in {dept}. Start: {month} {day} {year}. Reports to {manager_first} {manager_last}. {work_type} position.",
        ]
        structured = {
            "request_type": "Onboarding", "employee_name": f"{first} {last}",
            "employee_id": None, "department": dept, "role": role,
            "start_date": start_date, "manager": f"{manager_first} {manager_last}",
            "work_arrangement": work_type,
        }

    return random.choice(templates), structured


# ---- Category 5: Meeting Scheduling ----

MEETING_TYPES = [
    "sprint planning", "retrospective", "one-on-one", "all-hands",
    "design review", "code review", "client call", "project kickoff",
    "budget review", "incident postmortem", "training session",
    "performance review", "team standup", "strategy meeting",
]

LOCATIONS = [
    "Conference Room A", "Conference Room B", "Zoom", "Google Meet",
    "Teams", "Room 301", "Main Auditorium", "Slack Huddle",
]


def generate_meeting() -> tuple[str, dict]:
    first, last = random.choice(FIRST_NAMES), random.choice(LAST_NAMES)
    dept = random.choice(DEPARTMENTS)
    meeting_type = random.choice(MEETING_TYPES)
    location = random.choice(LOCATIONS)
    duration = random.choice([30, 45, 60, 90, 120])
    num_attendees = random.randint(2, 15)
    month = random.choice(["January", "February", "March", "April", "May", "June"])
    day = random.randint(1, 28)
    year = 2026
    hour = random.randint(8, 17)
    minute = random.choice(["00", "15", "30", "45"])

    templates = [
        f"{first} {last} from {dept} is scheduling a {meeting_type} on {month} {day}, {year} at {hour}:{minute}. Location: {location}. Duration: {duration} minutes. Expected attendees: {num_attendees}.",
        f"Meeting request: {meeting_type} organized by {first} {last} ({dept}). Date: {month} {day} {year}, {hour}:{minute}. Venue: {location}. It should last about {duration} minutes with {num_attendees} people.",
        f"Please book a {meeting_type} for {first} {last}'s team in {dept}. When: {month} {day}, {year} at {hour}:{minute}. Where: {location}. Duration: {duration} min. Attendees: {num_attendees}.",
        f"Calendar invite: {first} {last} ({dept}) needs a {duration}-minute {meeting_type} on {month} {day} {year} starting at {hour}:{minute} in {location}. {num_attendees} attendees expected.",
    ]

    text = random.choice(templates)
    date_str = f"{year}-{list(('January','February','March','April','May','June')).index(month)+1:02d}-{day:02d}"
    structured = {
        "request_type": "Meeting",
        "organizer": f"{first} {last}",
        "department": dept,
        "meeting_type": meeting_type,
        "date": date_str,
        "time": f"{hour:02d}:{minute}",
        "duration_minutes": duration,
        "location": location,
        "num_attendees": num_attendees,
    }
    return text, structured


def generate_meeting_partial() -> tuple[str, dict]:
    """Meeting requests with missing fields."""
    first, last = random.choice(FIRST_NAMES), random.choice(LAST_NAMES)
    dept = random.choice(DEPARTMENTS)
    meeting_type = random.choice(MEETING_TYPES)
    month = random.choice(["January", "February", "March", "April", "May", "June"])
    day = random.randint(1, 28)
    year = 2026
    hour = random.randint(8, 17)
    minute = random.choice(["00", "15", "30", "45"])
    date_str = f"{year}-{list(('January','February','March','April','May','June')).index(month)+1:02d}-{day:02d}"

    variant = random.choice(["no_location", "no_attendees", "no_duration", "no_location_no_attendees"])

    if variant == "no_location":
        duration = random.choice([30, 45, 60, 90, 120])
        num_attendees = random.randint(2, 15)
        templates = [
            f"{first} {last} from {dept} wants to schedule a {meeting_type} on {month} {day}, {year} at {hour}:{minute}. Duration: {duration} minutes. {num_attendees} attendees.",
            f"Meeting request: {meeting_type} by {first} {last} ({dept}), {month} {day} {year} at {hour}:{minute}. {duration} min, {num_attendees} people.",
        ]
        structured = {
            "request_type": "Meeting", "organizer": f"{first} {last}",
            "department": dept, "meeting_type": meeting_type,
            "date": date_str, "time": f"{hour:02d}:{minute}",
            "duration_minutes": duration, "location": None, "num_attendees": num_attendees,
        }
    elif variant == "no_attendees":
        duration = random.choice([30, 45, 60, 90, 120])
        location = random.choice(LOCATIONS)
        templates = [
            f"{first} {last} from {dept} is scheduling a {meeting_type} on {month} {day}, {year} at {hour}:{minute} in {location}. Duration: {duration} minutes.",
            f"Book a {meeting_type} for {first} {last} ({dept}): {month} {day} {year}, {hour}:{minute}, {location}, {duration} min.",
        ]
        structured = {
            "request_type": "Meeting", "organizer": f"{first} {last}",
            "department": dept, "meeting_type": meeting_type,
            "date": date_str, "time": f"{hour:02d}:{minute}",
            "duration_minutes": duration, "location": location, "num_attendees": None,
        }
    elif variant == "no_duration":
        location = random.choice(LOCATIONS)
        num_attendees = random.randint(2, 15)
        templates = [
            f"{first} {last} ({dept}) needs a {meeting_type} on {month} {day}, {year} at {hour}:{minute}. Location: {location}. {num_attendees} attendees expected.",
            f"Meeting: {meeting_type} organized by {first} {last} from {dept}. {month} {day} {year} at {hour}:{minute} in {location}. {num_attendees} people.",
        ]
        structured = {
            "request_type": "Meeting", "organizer": f"{first} {last}",
            "department": dept, "meeting_type": meeting_type,
            "date": date_str, "time": f"{hour:02d}:{minute}",
            "duration_minutes": None, "location": location, "num_attendees": num_attendees,
        }
    else:  # no_location_no_attendees
        duration = random.choice([30, 45, 60, 90, 120])
        templates = [
            f"{first} {last} from {dept} wants a {duration}-minute {meeting_type} on {month} {day}, {year} at {hour}:{minute}.",
            f"Schedule a {meeting_type} for {first} {last} ({dept}): {month} {day} {year}, {hour}:{minute}, {duration} minutes.",
        ]
        structured = {
            "request_type": "Meeting", "organizer": f"{first} {last}",
            "department": dept, "meeting_type": meeting_type,
            "date": date_str, "time": f"{hour:02d}:{minute}",
            "duration_minutes": duration, "location": None, "num_attendees": None,
        }

    return random.choice(templates), structured


# ---------------------------------------------------------------------------
# SECTION 3: ChatML formatter
# ---------------------------------------------------------------------------
# This wraps each (text, json) pair into the conversational format that
# fine-tuning frameworks expect. This is the "load" stage of our ETL.

SYSTEM_PROMPT = (
    "You are a data extraction assistant. Your job is to read unstructured text "
    "and extract the relevant information into a structured JSON object. "
    "Return ONLY valid JSON with no additional commentary. "
    "If a field's value is not explicitly stated in the text, set it to null. "
    "NEVER guess or invent information that is not present in the input."
)


def format_as_chatml(user_text: str, json_output: dict) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": json.dumps(json_output, indent=2)},
        ]
    }


# ---------------------------------------------------------------------------
# SECTION 4: Pipeline orchestrator
# ---------------------------------------------------------------------------
# Ties together generation, formatting, and writing.
# Distributes examples across categories for balanced training data.

# 10 generators: 5 complete + 5 partial.
# Round-robin gives 50 examples each = 250 complete + 250 partial out of 500.
GENERATORS = [
    generate_pto_request,
    generate_pto_request_partial,
    generate_it_ticket,
    generate_it_ticket_partial,
    generate_expense_report,
    generate_expense_report_partial,
    generate_onboarding,
    generate_onboarding_partial,
    generate_meeting,
    generate_meeting_partial,
]


def build_dataset(num_examples: int) -> list[dict]:
    dataset = []
    for i in range(num_examples):
        generator = GENERATORS[i % len(GENERATORS)]
        text, structured = generator()
        example = format_as_chatml(text, structured)
        dataset.append(example)

    random.shuffle(dataset)
    return dataset


def write_jsonl(dataset: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for example in dataset:
            f.write(json.dumps(example, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# SECTION 5: Entry point
# ---------------------------------------------------------------------------

def main():
    print(f"Generating {NUM_EXAMPLES} training examples...")
    dataset = build_dataset(NUM_EXAMPLES)

    write_jsonl(dataset, OUTPUT_PATH)
    print(f"Dataset saved to {OUTPUT_PATH}")
    print(f"Total examples: {len(dataset)}")

    category_counts = {}
    for example in dataset:
        assistant_msg = example["messages"][2]["content"]
        req_type = json.loads(assistant_msg).get("request_type", "Unknown")
        category_counts[req_type] = category_counts.get(req_type, 0) + 1

    print("\nExamples per category:")
    for cat, count in sorted(category_counts.items()):
        print(f"  {cat}: {count}")

    print(f"\nSample example (first in file):")
    print(json.dumps(dataset[0], indent=2))


if __name__ == "__main__":
    main()
