"""
generate_dataset.py
--------------------
Builds a labeled email dataset (text + label) for training the phishing
detector. Since public phishing datasets (Kaggle, Nazario corpus, etc.)
require external downloads, this script generates a realistic SYNTHETIC
dataset by combining MODULAR sentence components (greeting, urgency/threat
line, call-to-action, closing) - not fixed whole templates - so the model
has to learn general phishing signals (urgency language, suspicious links,
pressure tactics) instead of memorizing a handful of exact sentences.

To use a REAL dataset instead (recommended for a stronger portfolio result),
just replace data/sample_emails.csv with any CSV that has "text" and
"label" columns (label: 1 = phishing, 0 = legitimate) - e.g. the Kaggle
"Phishing Email Detection" dataset or the Enron-Spam dataset. Everything
downstream (feature_extractor.py, train.py) works unchanged.
"""

import csv
import random

random.seed(42)

COMPANIES = ["PayPal", "Netflix", "Amazon", "Microsoft", "Google", "Apple",
             "Chase Bank", "HDFC Bank", "ICICI Bank", "LinkedIn", "DHL", "FedEx",
             "Instagram", "Dropbox", "Spotify", "Wells Fargo"]

NAMES = ["John", "Priya", "Arun", "Sarah", "Michael", "Divya", "Robert",
         "Kavya", "David", "Ananya", "James", "Meera", "Rahul", "Emily",
         "Karthik", "Grace"]

SUSPICIOUS_DOMAINS = ["secure-verify-account.com", "login-update-now.net",
                       "account-alert-team.info", "billing-support-center.xyz",
                       "verify-user-portal.co", "reward-claim-center.top",
                       "customer-support-desk.online", "auth-check-service.net",
                       "id-confirmation-hub.xyz", "urgent-account-help.co"]

LEGIT_DOMAINS = ["company.com", "outlook.com", "workplace.co.in", "university.edu",
                  "teamspace.io", "myorg.org"]

# ---------------------------------------------------------------------------
# PHISHING - modular components. A phishing email = greeting + threat/urgency
# + call-to-action link + (optional) closing pressure line.
# ---------------------------------------------------------------------------
PHISH_GREETINGS = [
    "Dear {name},",
    "Dear Customer,",
    "Hello {name},",
    "Attention {name},",
    "Valued Customer,",
    "Dear Account Holder,",
]

PHISH_BODY = [
    "your {company} account has been suspended due to unusual activity.",
    "we detected a login attempt from an unrecognized device on your {company} account.",
    "your {company} payment of ${amount} could not be processed.",
    "your password will expire soon and your {company} account will be locked.",
    "there is a problem with your billing information on file with {company}.",
    "you have an unclaimed refund of ${amount} waiting from {company}.",
    "you have been selected to receive a ${amount} {company} gift card.",
    "we noticed suspicious sign-in activity on your {company} account from an unknown location.",
    "your {company} account will be permanently deactivated due to a policy violation.",
    "your subscription payment for {company} has failed and needs to be updated.",
]

PHISH_CTA = [
    "Verify your identity immediately at http://{domain}/verify.",
    "Click here now to secure your account: http://{domain}/secure-login.",
    "Confirm your details right away at http://{domain}/confirm-account.",
    "Update your billing information here: http://{domain}/billing.",
    "Claim your reward now before it expires: http://{domain}/claim-reward.",
    "Reset your password immediately at http://{domain}/reset-password.",
    "Log in now to avoid losing access: http://{domain}/account-access.",
    # A handful of CTAs point to a raw IP address instead of a domain - a
    # classic phishing tell (legitimate businesses don't link to bare IPs).
    "Verify your account now at http://{ip}/login before it's too late.",
    "Click here to confirm: http://{ip}/secure-verify.",
]

SUSPICIOUS_IPS = ["185.23.44.19", "192.168.5.23", "45.9.148.201", "103.21.58.7",
                    "77.68.100.14", "91.219.237.5"]

PHISH_CLOSING = [
    "This link expires in 30 minutes, act fast!",
    "Failure to act within 24 hours will result in permanent suspension.",
    "Immediate action is required to avoid loss of access.",
    "Offer expires soon, verify now to claim it.",
    "This is your final notice before account closure.",
    "Act now, this cannot be undone once your account is locked.",
    "",  # sometimes no extra closing line
]

# ---------------------------------------------------------------------------
# LEGITIMATE - modular components, everyday work/personal correspondence.
# ---------------------------------------------------------------------------
LEGIT_GREETINGS = [
    "Hi {name},",
    "Hello {name},",
    "Hi team,",
    "Dear {name},",
    "Hey {name},",
]

LEGIT_BODY = [
    "just a reminder that our team meeting is scheduled for tomorrow at 10 AM.",
    "your order from {company} has shipped and should arrive in 3-5 business days.",
    "I've reviewed the document you shared and left a few comments.",
    "your subscription renewal for {company} is coming up next month, no action needed.",
    "sharing the notes from today's planning meeting, please check the assigned tasks.",
    "welcome to {company}! here's some information to help you get started.",
    "your monthly statement from {company} is now available in your account dashboard.",
    "just checking in on the project timeline we discussed last week.",
    "thanks for your email, I'll get back to you with a full answer by Friday.",
    "the invoice for last month has been processed and filed as usual.",
]

# About half of legit CTAs include a normal-looking link (to a clean,
# non-red-flag domain) so the model learns that URLs alone don't mean
# phishing - it's the domain characteristics + surrounding language that
# matter (mirrors LEGIT_DOMAINS, which are plain/clean, vs the keyword-
# stuffed SUSPICIOUS_DOMAINS used for phishing).
LEGIT_CTA = [
    "Let me know if you have any questions.",
    "You can track your order at http://{legit_domain}/orders as usual.",
    "Let's sync up on a call this week if that works for you.",
    "No action is needed on your end for this.",
    "You can view the full notes at http://{legit_domain}/notes/{ref}.",
    "Happy to hop on a quick call if that's easier.",
    "Feel free to reply here whenever is convenient.",
    "The document is here: http://{legit_domain}/docs/{ref} if you want to take a look.",
    "You can download your statement at http://{legit_domain}/statements.",
    "Here's the invoice link for your records: http://{legit_domain}/invoices/{ref}.",
]

LEGIT_CLOSING = [
    "Thanks!",
    "Best regards.",
    "Talk soon.",
    "Have a great day!",
    "Appreciate it.",
    "",
]


def _fill(text: str) -> str:
    return text.format(
        name=random.choice(NAMES),
        company=random.choice(COMPANIES),
        domain=random.choice(SUSPICIOUS_DOMAINS),
        legit_domain=random.choice(LEGIT_DOMAINS),
        ip=random.choice(SUSPICIOUS_IPS),
        amount=random.choice([99, 149, 250, 499, 750, 1000]),
        ref=random.randint(1000, 9999),
    )


def _make_phishing_email() -> str:
    parts = [
        _fill(random.choice(PHISH_GREETINGS)),
        _fill(random.choice(PHISH_BODY)),
        _fill(random.choice(PHISH_CTA)),
        random.choice(PHISH_CLOSING),
    ]
    return " ".join(p for p in parts if p)


def _make_legit_email() -> str:
    parts = [
        _fill(random.choice(LEGIT_GREETINGS)),
        _fill(random.choice(LEGIT_BODY)),
        _fill(random.choice(LEGIT_CTA)),
        random.choice(LEGIT_CLOSING),
    ]
    return " ".join(p for p in parts if p)


def generate_dataset(n_per_class: int = 250):
    """Generate n_per_class phishing + n_per_class legitimate emails."""
    seen = set()
    rows = []

    def add_unique(make_fn, label, target_count):
        count = 0
        attempts = 0
        while count < target_count and attempts < target_count * 20:
            attempts += 1
            text = make_fn()
            if text in seen:
                continue
            seen.add(text)
            rows.append({"text": text, "label": label})
            count += 1

    add_unique(_make_phishing_email, 1, n_per_class)
    add_unique(_make_legit_email, 0, n_per_class)

    random.shuffle(rows)
    return rows


def save_csv(rows, path="data/sample_emails.csv"):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "label"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} emails to {path}")


if __name__ == "__main__":
    rows = generate_dataset(n_per_class=250)
    save_csv(rows)
