import re
import ipaddress
import pandas as pd
import tldextract

from urllib.parse import urlparse

SUSPICIOUS_WORDS = [
    "login",
    "verify",
    "update",
    "secure",
    "account",
    "banking",
    "signin",
    "password",
    "confirm",
    "wallet",
]

SHORTENERS = [
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "goo.gl",
    "is.gd",
    "ow.ly",
    "shorturl.at",
]

TLD_EXTRACT = tldextract.TLDExtract(suffix_list_urls=None)


def normalize_url_text(url):
    """Normalize URL text consistently for training and prediction."""
    url = str(url).strip().lower()
    url = re.sub(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", "", url)
    return url


def extract_features(url):

    url = str(url).strip()
    normalized_url = normalize_url_text(url)

    try:
        if "://" not in url:
            parsed = urlparse("//" + url)
        else:
            parsed = urlparse(url)

        domain = parsed.hostname or ""
        path = parsed.path
        query = parsed.query

    except ValueError:
        domain = ""
        path = ""
        query = ""

    domain = domain.lower()

    url_length = len(normalized_url)
    domain_length = len(domain)
    dots = normalized_url.count(".")
    hyphens = normalized_url.count("-")
    underscores = normalized_url.count("_")
    digits = sum(char.isdigit() for char in normalized_url)
    special_chars = len(re.findall(r"[^a-zA-Z0-9]", normalized_url))

    try:
        ipaddress.ip_address(domain)
        has_ip = 1
    except ValueError:
        has_ip = 0

    is_shortened = int(
        any(
            domain == shortener or domain.endswith("." + shortener)
            for shortener in SHORTENERS
        )
    )

    has_at = int("@" in normalized_url)

    has_suspicious_word = int(any(word in normalized_url for word in SUSPICIOUS_WORDS))

    extracted_domain = TLD_EXTRACT(domain)

    if extracted_domain.domain and extracted_domain.suffix:
        registered_domain = extracted_domain.domain + "." + extracted_domain.suffix
    else:
        registered_domain = domain

    subdomains = (
        extracted_domain.subdomain.split(".") if extracted_domain.subdomain else []
    )

    subdomains = [part for part in subdomains if part.lower() != "www"]

    subdomain_count = len(subdomains)
    registered_domain_length = len(registered_domain)
    path_length = len(path)
    query_length = len(query)

    return {
        "url_length": url_length,
        "domain_length": domain_length,
        "dots": dots,
        "hyphens": hyphens,
        "underscores": underscores,
        "digits": digits,
        "special_chars": special_chars,
        "has_ip": has_ip,
        "is_shortened": is_shortened,
        "has_at": has_at,
        "has_suspicious_word": has_suspicious_word,
        "subdomain_count": subdomain_count,
        "registered_domain_length": registered_domain_length,
        "path_length": path_length,
        "query_length": query_length,
    }


if __name__ == "__main__":

    print("Loading cleaned dataset...")

    df = pd.read_csv("dataset/cleaned_urls.csv")

    print("Extracting URL features...")

    features = pd.DataFrame(df["url"].apply(extract_features).tolist())

    final_df = pd.concat(
        [df[["url", "label"]].reset_index(drop=True), features], axis=1
    )

    final_df.to_csv("dataset/features_urls.csv", index=False)

    print("\nFeature extraction completed!")
    print(final_df.head())
    print("\nFinal dataset shape:", final_df.shape)
    print("Total numerical features:", len(features.columns))
    print("Saved as dataset/features_urls.csv")
