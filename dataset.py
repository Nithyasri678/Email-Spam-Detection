"""
dataset.py

Email Spam Detection - Dataset Preparation Script
----------------------------------------------------
This script prepares the dataset used to train the spam classifier.

Workflow:
1. Try to download a real, publicly available SMS/Email spam dataset
   (the classic "SMS Spam Collection" dataset, hosted on GitHub as a
   plain CSV mirror).
2. If the download fails for any reason (no internet, blocked network,
   changed URL, etc.), fall back to a built-in offline dataset so the
   project keeps working without an internet connection.
3. Clean the data (remove missing values / duplicates, normalize labels).
4. Save the final, cleaned dataset as "spam_dataset.csv" with exactly
   two columns: "message" and "label" (label is "spam" or "ham").
5. Print a short summary of the dataset that was created.

Run:
    python dataset.py
"""

import os
import sys
import pandas as pd

OUTPUT_FILE = "spam_dataset.csv"

# A well-known, public mirror of the SMS Spam Collection dataset in CSV form.
# If this URL cannot be reached, the script automatically falls back to the
# built-in offline dataset below.
REMOTE_URL = (
    "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/"
    "master/data/sms.tsv"
)


def download_remote_dataset():
    """
    Attempt to download a real public spam dataset.
    Returns a pandas DataFrame with columns ['message', 'label'] on success,
    or None if the download / parsing fails for any reason.
    """
    try:
        print("Attempting to download public spam dataset...")
        df = pd.read_csv(REMOTE_URL, sep="\t", header=None, names=["label", "message"])

        if df.empty:
            raise ValueError("Downloaded dataset is empty.")

        df = df[["message", "label"]]
        print("Download successful.")
        return df

    except Exception as error:
        print(f"Could not download remote dataset ({error}).")
        print("Falling back to built-in offline dataset...")
        return None


def build_fallback_dataset():
    """
    A hand-curated, offline dataset used when there is no internet
    connection or the remote dataset cannot be downloaded.
    Contains a realistic mix of spam and ham (non-spam) messages so
    the model can still train and demonstrate properly.
    """

    spam_messages = [
        "Congratulations! You have won a $1000 Walmart gift card. Click here to claim now!",
        "URGENT! Your bank account has been suspended. Verify your details immediately.",
        "You have been selected for a free iPhone 15! Claim your prize before it expires.",
        "WINNER!! As a valued customer you have been selected to receive a cash reward of $5000.",
        "Get rich quick! Invest $100 today and earn $10000 in one week guaranteed.",
        "FREE entry into our $10,000 weekly prize draw. Text WIN to 80086 now!",
        "Your loan of $50000 has been pre-approved. No credit check required. Apply now!",
        "Hot singles in your area are waiting to chat with you right now. Click here.",
        "Congratulations! You've won a lottery of 2,000,000 USD. Send your bank details to claim.",
        "Limited time offer! Buy one get one free on all products. Shop now before it's gone!",
        "Your account has been compromised. Reset your password immediately using this link.",
        "You have an unclaimed package waiting. Pay a small fee of $2.99 to release it.",
        "Congratulations, your number has won 500000 in the UK National Lottery promo.",
        "Click here to unlock exclusive adult content for free. No credit card needed.",
        "URGENT: Your Netflix subscription payment failed. Update your billing info now.",
        "You are pre-approved for a credit card with a $20000 limit. Apply in 2 minutes.",
        "Earn $500 a day working from home. No experience needed. Sign up now!",
        "Claim your free vacation package to the Bahamas! Limited seats available, act now!",
        "This is your final notice: pay your outstanding fine of $299 or face legal action.",
        "Amazing weight loss pill! Lose 10kg in 7 days guaranteed. Order now with 50% off.",
        "You have 1 new voicemail regarding your car warranty. Call now to renew.",
        "CONGRATULATIONS! Your email was randomly selected to win a brand new MacBook Pro.",
        "Double your Bitcoin investment in 24 hours! Limited slots, click to join now.",
        "Your prize of 250000 pounds has been reserved. Reply with your full name to claim.",
        "Cheap meds online, no prescription needed! Buy now and save up to 80%.",
        "You've been chosen for a special cashback offer. Click the link to receive $150.",
        "Reminder: Your subscription is about to expire. Renew now to avoid service interruption and pay $9.99.",
        "Act now! Your PayPal account will be locked in 24 hours unless you verify.",
        "FREE RINGTONE! Text TONE to 87000 to get the latest hit ringtone for your phone.",
        "You are the lucky winner of our anniversary sweepstakes. Claim your $10,000 prize today.",
    ]

    ham_messages = [
        "Hey, are we still meeting for lunch tomorrow at 1 PM?",
        "Can you send me the notes from today's class? I missed the last lecture.",
        "Happy birthday! Hope you have an amazing day, let's catch up soon.",
        "Don't forget to bring your laptop for tomorrow's project presentation.",
        "The meeting has been rescheduled to 3 PM on Friday, please update your calendar.",
        "Thanks for helping me with the assignment yesterday, really appreciate it.",
        "Mom, I'll be home late tonight, don't wait up for dinner.",
        "Can we reschedule our call to next week? Something urgent came up.",
        "I finished the report, sending it over to you in a few minutes.",
        "Are you coming to college tomorrow? We have the lab exam.",
        "Let's plan a trip to the mountains this weekend if the weather is good.",
        "Please review the attached document and let me know your feedback by Monday.",
        "I'll pick you up from the station around 6, text me when you land.",
        "The professor extended the assignment deadline to next Wednesday.",
        "Congratulations on your new job! We should celebrate this weekend.",
        "Can you help me move some furniture this Saturday afternoon?",
        "Just checking in, how are you feeling after the surgery?",
        "Reminder: Team stand-up meeting starts in 10 minutes on Zoom.",
        "I left my charger at your place, can I come pick it up later?",
        "The library closes at 8 PM today, let's finish before that.",
        "Let's grab coffee before the seminar starts tomorrow morning.",
        "I booked the tickets for the movie tonight, show starts at 7.",
        "Please confirm if you received my email with the project proposal.",
        "Can you proofread my resume before I send it to the recruiter?",
        "We need to submit the group assignment by tomorrow evening, let's divide the work.",
        "Thanks for the birthday gift, it means a lot to me!",
        "I'm running a bit late, please start the meeting without me.",
        "Did you finish studying for the database exam? Want to revise together?",
        "The internet at home is down, I'll join the call from the library.",
        "Great job on the presentation today, the professor seemed impressed.",
    ]

    rows = [{"message": m, "label": "spam"} for m in spam_messages]
    rows += [{"message": m, "label": "ham"} for m in ham_messages]

    return pd.DataFrame(rows)


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw dataset:
      - Ensure required columns exist.
      - Drop missing values.
      - Normalize label text (lowercase, strip whitespace).
      - Keep only valid labels ("spam" / "ham").
      - Remove duplicate messages.
      - Reset the index.
    """
    if "message" not in df.columns or "label" not in df.columns:
        raise ValueError("Dataset must contain 'message' and 'label' columns.")

    df = df[["message", "label"]].copy()

    # Drop rows with missing message/label
    df.dropna(subset=["message", "label"], inplace=True)

    # Normalize text
    df["message"] = df["message"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip().str.lower()

    # Keep only rows where label is spam or ham
    df = df[df["label"].isin(["spam", "ham"])]

    # Remove empty messages
    df = df[df["message"].str.len() > 0]

    # Remove duplicate messages
    df.drop_duplicates(subset=["message"], inplace=True)

    df.reset_index(drop=True, inplace=True)
    return df


def main():
    print("=" * 50)
    print("EMAIL SPAM DETECTION - DATASET PREPARATION")
    print("=" * 50)

    df = download_remote_dataset()

    if df is None or df.empty:
        df = build_fallback_dataset()
        source = "built-in offline dataset"
    else:
        source = "downloaded public dataset"

    df = clean_dataset(df)

    if df.empty:
        print("ERROR: Final dataset is empty after cleaning. Exiting.")
        sys.exit(1)

    df.to_csv(OUTPUT_FILE, index=False)

    total = len(df)
    spam_count = int((df["label"] == "spam").sum())
    ham_count = int((df["label"] == "ham").sum())

    print()
    print(f"Dataset source: {source}")
    print("Dataset created successfully!")
    print(f"Total messages: {total}")
    print(f"Spam messages: {spam_count}")
    print(f"Ham messages: {ham_count}")
    print(f"Saved to: {os.path.abspath(OUTPUT_FILE)}")
    print("=" * 50)


if __name__ == "__main__":
    main()
