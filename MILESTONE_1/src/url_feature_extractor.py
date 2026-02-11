import re
import pandas as pd
from urllib.parse import urlparse
import joblib

# -----------------------------
# Load trained model
# -----------------------------
model = joblib.load("../models/xgboost_phishing_model.pkl")

# -----------------------------
# URL feature extraction
# -----------------------------
def extract_url_features(url):
    parsed = urlparse(url)

    features = {}

    # Basic URL features
    features["length_url"] = len(url)
    features["length_hostname"] = len(parsed.hostname) if parsed.hostname else 0
    features["ip"] = 1 if re.match(r"\d+\.\d+\.\d+\.\d+", url) else 0
    features["nb_dots"] = url.count(".")
    features["nb_hyphens"] = url.count("-")
    features["nb_at"] = url.count("@")
    features["nb_qm"] = url.count("?")
    features["nb_and"] = url.count("&")
    features["nb_or"] = url.count("|")
    features["nb_eq"] = url.count("=")
    features["nb_underscore"] = url.count("_")
    features["nb_tilde"] = url.count("~")
    features["nb_percent"] = url.count("%")
    features["nb_slash"] = url.count("/")
    features["nb_star"] = url.count("*")
    features["nb_colon"] = url.count(":")
    features["nb_comma"] = url.count(",")
    features["nb_semicolumn"] = url.count(";")
    features["nb_dollar"] = url.count("$")
    features["nb_space"] = url.count(" ")
    features["nb_www"] = 1 if "www" in url.lower() else 0
    features["nb_com"] = 1 if ".com" in url.lower() else 0
    features["nb_dslash"] = url.count("//")
    features["http_in_path"] = 1 if "http" in parsed.path.lower() else 0
    features["https_token"] = 1 if "https" in url.lower() else 0
    features["ratio_digits_url"] = sum(c.isdigit() for c in url) / len(url)
    features["ratio_digits_host"] = (
        sum(c.isdigit() for c in parsed.hostname) / len(parsed.hostname)
        if parsed.hostname else 0
    )

    # Features we cannot extract in real-time → default safely
    default_zero_features = [
        "punycode","port","tld_in_path","tld_in_subdomain",
        "abnormal_subdomain","nb_subdomains","prefix_suffix",
        "random_domain","shortening_service","path_extension",
        "nb_redirection","nb_external_redirection","length_words_raw",
        "char_repeat","shortest_words_raw","shortest_word_host",
        "shortest_word_path","longest_words_raw","longest_word_host",
        "longest_word_path","avg_words_raw","avg_word_host",
        "avg_word_path","phish_hints","domain_in_brand",
        "brand_in_subdomain","brand_in_path","suspecious_tld",
        "statistical_report","nb_hyperlinks","ratio_intHyperlinks",
        "ratio_extHyperlinks","ratio_nullHyperlinks","nb_extCSS",
        "ratio_intRedirection","ratio_extRedirection",
        "ratio_intErrors","ratio_extErrors","login_form",
        "external_favicon","links_in_tags","submit_email",
        "ratio_intMedia","ratio_extMedia","sfh","iframe",
        "popup_window","safe_anchor","onmouseover","right_clic",
        "empty_title","domain_in_title","domain_with_copyright",
        "whois_registered_domain","domain_registration_length",
        "domain_age","web_traffic","dns_record","google_index",
        "page_rank"
    ]

    for f in default_zero_features:
        features[f] = 0

    return features

# -----------------------------
# Predict function
# -----------------------------
def predict_url(url):
    features = extract_url_features(url)
    df = pd.DataFrame([features])

    prediction = model.predict(df)[0]

    return "🚨 Phishing Website" if prediction == 1 else "✅ Legitimate Website"


# -----------------------------
# Run directly
# -----------------------------
if __name__ == "__main__":
    test_url = input("Enter URL to test: ")
    result = predict_url(test_url)
    print("Prediction:", result)
