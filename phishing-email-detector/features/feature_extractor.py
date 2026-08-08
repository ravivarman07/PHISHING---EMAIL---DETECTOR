"""
feature_extractor.py
---------------------
Hand-engineered features that capture common phishing signals, used
alongside TF-IDF text features in the model pipeline:

  - Number of URLs in the email
  - Whether any URL uses a raw IP address instead of a domain
  - Presence of urgency/pressure keywords ("verify now", "act immediately")
  - Count of suspicious/finance-related keywords ("password", "suspended",
    "account", "gift card", "refund", etc.)
  - Number of exclamation marks
  - Fraction of the text in ALL CAPS (shouting)
  - Email length (character count)

These are implemented as a scikit-learn compatible Transformer
(BaseEstimator + TransformerMixin) so they can be combined with the
TF-IDF vectorizer inside a single Pipeline via FeatureUnion.
"""

import re
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

URL_PATTERN = re.compile(r"https?://([^\s/]+)")
IP_URL_PATTERN = re.compile(r"https?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}")

# Keywords that legitimate brand domains rarely contain but phishing/
# typosquatted domains often do (e.g. "secure-verify-account.com" instead
# of the real "paypal.com"). This is a much stronger signal than "has a URL"
# on its own - most legitimate emails contain links too.
DOMAIN_RED_FLAG_WORDS = [
    "secure", "verify", "login", "account", "update", "confirm", "support",
    "alert", "billing", "auth", "id-", "help", "service", "reward", "claim",
]

# TLDs disproportionately used for throwaway/abuse domains in phishing
# campaigns, versus the handful of TLDs most legitimate business mail uses.
UNCOMMON_TLDS = [".xyz", ".top", ".online", ".info", ".club", ".work",
                  ".support", ".click", ".co"]

URGENCY_KEYWORDS = [
    "urgent", "immediately", "act now", "verify now", "expires", "24 hours",
    "act fast", "limited time", "click here", "click immediately",
    "will be suspended", "will be closed", "confirm your", "act immediately",
]

SUSPICIOUS_KEYWORDS = [
    "password", "account", "suspended", "verify", "click", "bank",
    "gift card", "refund", "billing", "security alert", "login",
    "update your", "confirm", "unauthorized", "reward", "claim",
]


class PhishingFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extracts numeric phishing-indicator features from raw email text."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        features = []
        for text in X:
            text_lower = text.lower()
            domains = URL_PATTERN.findall(text)  # domain part of each URL only

            num_urls = len(domains)
            has_ip_url = 1 if IP_URL_PATTERN.search(text) else 0

            # URL-quality signals (matter more than raw URL count - legit
            # emails have links too, but rarely to keyword-stuffed domains).
            domain_red_flags = sum(
                1 for d in domains for kw in DOMAIN_RED_FLAG_WORDS if kw in d.lower()
            )
            domain_hyphens = sum(d.count("-") for d in domains)
            uncommon_tld_count = sum(
                1 for d in domains for tld in UNCOMMON_TLDS if d.lower().endswith(tld)
            )

            urgency_count = sum(1 for kw in URGENCY_KEYWORDS if kw in text_lower)
            suspicious_count = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in text_lower)
            exclamation_count = text.count("!")
            length = len(text)

            words = text.split()
            caps_words = [w for w in words if w.isupper() and len(w) > 2]
            caps_ratio = len(caps_words) / len(words) if words else 0

            features.append([
                num_urls,
                has_ip_url,
                domain_red_flags,
                domain_hyphens,
                uncommon_tld_count,
                urgency_count,
                suspicious_count,
                exclamation_count,
                length,
                caps_ratio,
            ])

        return np.array(features, dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.array([
            "num_urls", "has_ip_url", "domain_red_flag_words", "domain_hyphen_count",
            "uncommon_tld_count", "urgency_keyword_count", "suspicious_keyword_count",
            "exclamation_count", "email_length", "caps_word_ratio",
        ])
