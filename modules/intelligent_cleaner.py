import pandas as pd
import numpy as np
import re
from typing import Optional
from datetime import datetime
import unicodedata

# Spell checker for typo correction in comments
try:
    from spellchecker import SpellChecker
    spell = SpellChecker()
    SPELL_CHECK_AVAILABLE = True
except ImportError:
    spell = None
    SPELL_CHECK_AVAILABLE = False

def clean_age(series: pd.Series) -> pd.Series:
    def convert_age(age):
        if pd.isna(age):
            return np.nan
        if isinstance(age, (int, float)):
            return age if 0 < age < 120 else np.nan
        age_str = str(age).lower().strip()
        text_to_num = {
            'twenty five': 25, 'twenty-five': 25, 'twenty': 20, 'thirty': 30, 'forty': 40, 'fifty': 50,
            'sixty': 60, 'seventy': 70, 'eighty': 80, 'ninety': 90
        }
        if age_str in text_to_num:
            return text_to_num[age_str]
        numbers = re.findall(r'\d+', age_str)
        if numbers:
            num = int(numbers[0])
            return num if 0 < num < 120 else np.nan
        return np.nan
    cleaned = series.apply(convert_age)
    return cleaned

def clean_phone(series: pd.Series) -> pd.Series:
    """Standardize phone number formats."""
    def format_phone(phone):
        if pd.isna(phone):
            return np.nan
        phone_str = str(phone).strip()
        # Remove all non-digit characters
        digits = re.sub(r'\D', '', phone_str)
        if len(digits) == 10:
            return f"({digits[:3]}) {digits[3:6]}-{digits[6:]}"
        elif len(digits) == 11 and digits[0] == '1':
            return f"({digits[1:4]}) {digits[4:7]}-{digits[7:]}"
        elif len(digits) == 7:
            return f"{digits[:3]}-{digits[3:]}"
        return phone_str  # Return original if can't format
    return series.apply(format_phone)

def clean_email(series: pd.Series) -> pd.Series:
    """Validate and clean email addresses."""
    def validate_email(email):
        if pd.isna(email):
            return np.nan
        email_str = str(email).lower().strip()
        # Basic email validation pattern
        pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
        if re.match(pattern, email_str):
            return email_str
        return np.nan  # Invalid email
    return series.apply(validate_email)

def clean_date(series: pd.Series) -> pd.Series:
    """Parse and standardize date formats."""
    def parse_date(date_val):
        if pd.isna(date_val):
            return np.nan
        date_str = str(date_val).strip()
        # Common date formats
        formats = [
            '%Y-%m-%d', '%m/%d/%Y', '%d/%m/%Y', '%Y/%m/%d',
            '%m-%d-%Y', '%d-%m-%Y', '%b %d, %Y', '%B %d, %Y'
        ]
        for fmt in formats:
            try:
                return pd.to_datetime(date_str, format=fmt)
            except:
                continue
        # Try pandas automatic parsing
        try:
            return pd.to_datetime(date_str)
        except:
            return np.nan
    return series.apply(parse_date)

def clean_currency(series: pd.Series, currency_symbol: str = '$') -> pd.Series:
    """Convert currency strings to numeric values."""
    def convert_currency(val):
        if pd.isna(val):
            return np.nan
        if isinstance(val, (int, float)):
            return val
        val_str = str(val).replace(currency_symbol, '').replace(',', '').strip()
        # Handle text representations
        text_to_num = {
            'one thousand': 1000, 'two thousand': 2000, 'five thousand': 5000,
            'ten thousand': 10000, 'fifty thousand': 50000, 'one hundred thousand': 100000
        }
        val_lower = val_str.lower()
        if val_lower in text_to_num:
            return text_to_num[val_lower]
        # Extract numbers
        numbers = re.findall(r'\d+\.?\d*', val_str)
        if numbers:
            return float(numbers[0])
        return np.nan
    return series.apply(convert_currency)

def clean_percentage(series: pd.Series) -> pd.Series:
    """Convert percentage strings to decimal values."""
    def convert_percentage(val):
        if pd.isna(val):
            return np.nan
        if isinstance(val, (int, float)):
            return val / 100 if val > 1 else val
        val_str = str(val).replace('%', '').strip()
        try:
            num = float(val_str)
            return num / 100 if num > 1 else num
        except:
            return np.nan
    return series.apply(convert_percentage)

def clean_text_case(series: pd.Series, case_type: str = 'title') -> pd.Series:
    """Standardize text case (title, upper, lower, sentence)."""
    def apply_case(text):
        if pd.isna(text) or not isinstance(text, str):
            return text
        text = text.strip()
        if case_type == 'title':
            return text.title()
        elif case_type == 'upper':
            return text.upper()
        elif case_type == 'lower':
            return text.lower()
        elif case_type == 'sentence':
            return text.capitalize()
        return text
    return series.apply(apply_case)

def clean_whitespace(series: pd.Series) -> pd.Series:
    """Remove extra whitespace and normalize spacing."""
    def normalize_whitespace(text):
        if pd.isna(text) or not isinstance(text, str):
            return text
        # Normalize unicode whitespace
        text = unicodedata.normalize('NFKC', text)
        # Replace multiple spaces with single space
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    return series.apply(normalize_whitespace)

def clean_special_chars(series: pd.Series, remove_chars: str = '') -> pd.Series:
    """Remove or replace special characters."""
    def clean_chars(text):
        if pd.isna(text) or not isinstance(text, str):
            return text
        if remove_chars:
            for char in remove_chars:
                text = text.replace(char, '')
        # Remove control characters
        text = ''.join(char for char in text if unicodedata.category(char)[0] != 'C')
        return text.strip()
    return series.apply(clean_chars)

def clean_gender(series: pd.Series, name_series: Optional[pd.Series] = None) -> pd.Series:
    def standardize_gender(gender, name=None):
        if pd.isna(gender):
            return 'Other'
        gender_str = str(gender).lower().strip()
        if gender_str in ['m', 'male', 'man']:
            return 'Male'
        elif gender_str in ['f', 'female', 'fem', 'woman']:
            return 'Female'
        elif gender_str in ['other', 'unspecified', 'unknown']:
            return 'Other'
        # Try to infer from name (very basic)
        if name:
            if str(name).lower() in ['rebecca', 'nancy', 'melissa', 'donna', 'erica']:
                return 'Female'
            if str(name).lower() in ['frank', 'brian', 'jeremy']:
                return 'Male'
        return 'Other'
    if name_series is not None:
        cleaned = [standardize_gender(g, n) for g, n in zip(series, name_series)]
        return pd.Series(cleaned, index=series.index)
    else:
        return series.apply(standardize_gender)

def clean_country(series: pd.Series) -> pd.Series:
    def fix_country(country):
        if pd.isna(country):
            return 'Unknown'
        country_str = str(country).strip().lower()
        fixes = {
            'canda': 'Canada', 'uk': 'United Kingdom', 'usa': 'United States', 'us': 'United States',
            'united kingdom': 'United Kingdom', 'england': 'United Kingdom', '123': 'Unknown'
        }
        return fixes.get(country_str, country_str.title())
    return series.apply(fix_country)

def clean_subscription(series: pd.Series) -> pd.Series:
    def standardize_subscription(val):
        if pd.isna(val):
            return False
        val_str = str(val).lower().strip()
        if val_str in ['yes', 'true', '1', 'y', 'active', 'subscribed']:
            return True
        elif val_str in ['no', 'false', '0', 'n', 'inactive', 'unsubscribed']:
            return False
        return False
    return series.apply(standardize_subscription)

def clean_income(series: pd.Series) -> pd.Series:
    def convert_income(val):
        if pd.isna(val):
            return np.nan
        if isinstance(val, (int, float)):
            return val if 0 <= val < 1e7 else np.nan
        val_str = str(val).lower().replace(',', '').replace('$', '').strip()
        text_to_num = {'thirty thousand': 30000, 'fifty thousand': 50000, 'one hundred thousand': 100000}
        if val_str in text_to_num:
            return text_to_num[val_str]
        numbers = re.findall(r'\d+', val_str)
        if numbers:
            num = float(numbers[0])
            return num if 0 <= num < 1e7 else np.nan
        return np.nan
    return series.apply(convert_income)

def clean_comments(series: pd.Series) -> pd.Series:
    """Clean comments column - correct typos using spell checker."""
    def correct_typos(text):
        if not isinstance(text, str):
            return text
        if SPELL_CHECK_AVAILABLE and spell:
            words = text.split()
            corrected_words = []
            for word in words:
                if word.isalpha() and len(word) > 2:  # Only check words longer than 2 chars
                    correction = spell.correction(word)
                    corrected_words.append(correction if correction else word)
                else:
                    corrected_words.append(word)
            return ' '.join(corrected_words)
        return text  # fallback: no correction
    return series.apply(correct_typos)

def intelligent_clean(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    colmap = {c.lower().replace(' ', ''): c for c in cleaned.columns}
    
    # Age
    for age_col in ['age']:
        if age_col in [c.lower().replace(' ', '') for c in cleaned.columns]:
            cleaned[colmap[age_col]] = clean_age(cleaned[colmap[age_col]])
    
    # Phone numbers
    for phone_col in ['phone', 'phonenumber', 'telephone', 'mobile']:
        if phone_col in [c.lower().replace(' ', '') for c in cleaned.columns]:
            cleaned[colmap[phone_col]] = clean_phone(cleaned[colmap[phone_col]])
    
    # Email addresses
    for email_col in ['email', 'emailaddress']:
        if email_col in [c.lower().replace(' ', '') for c in cleaned.columns]:
            cleaned[colmap[email_col]] = clean_email(cleaned[colmap[email_col]])
    
    # Dates
    for date_col in ['date', 'birthdate', 'joindate', 'createdate']:
        if date_col in [c.lower().replace(' ', '') for c in cleaned.columns]:
            cleaned[colmap[date_col]] = clean_date(cleaned[colmap[date_col]])
    
    # Currency/Income
    for curr_col in ['income', 'salary', 'price', 'amount', 'cost']:
        if curr_col in [c.lower().replace(' ', '') for c in cleaned.columns]:
            cleaned[colmap[curr_col]] = clean_currency(cleaned[colmap[curr_col]])
    
    # Percentages
    for pct_col in ['percentage', 'rate', 'discount', 'commission']:
        if pct_col in [c.lower().replace(' ', '') for c in cleaned.columns]:
            cleaned[colmap[pct_col]] = clean_percentage(cleaned[colmap[pct_col]])
    
    # Text fields - apply case and whitespace cleaning
    for text_col in ['name', 'fullname', 'firstname', 'lastname', 'address', 'city', 'state']:
        if text_col in [c.lower().replace(' ', '') for c in cleaned.columns]:
            cleaned[colmap[text_col]] = clean_whitespace(cleaned[colmap[text_col]])
            cleaned[colmap[text_col]] = clean_text_case(cleaned[colmap[text_col]], 'title')
    
    # Gender
    for gender_col in ['gender']:
        if gender_col in [c.lower().replace(' ', '') for c in cleaned.columns]:
            name_col = None
            for n in ['name', 'full name', 'first name']:
                if n in [c.lower().replace(' ', '') for c in cleaned.columns]:
                    name_col = colmap[n]
            if name_col:
                cleaned[colmap[gender_col]] = clean_gender(cleaned[colmap[gender_col]], cleaned[name_col])
            else:
                cleaned[colmap[gender_col]] = clean_gender(cleaned[colmap[gender_col]])
    
    # Country
    for country_col in ['country']:
        if country_col in [c.lower().replace(' ', '') for c in cleaned.columns]:
            cleaned[colmap[country_col]] = clean_country(cleaned[colmap[country_col]])
    
    # Subscription
    for sub_col in ['subscription', 'is_active', 'subscribed']:
        if sub_col in [c.lower().replace(' ', '') for c in cleaned.columns]:
            cleaned[colmap[sub_col]] = clean_subscription(cleaned[colmap[sub_col]])
    
    # Comments
    for comm_col in ['comments', 'description', 'review', 'notes']:
        if comm_col in [c.lower().replace(' ', '') for c in cleaned.columns]:
            cleaned[colmap[comm_col]] = clean_comments(cleaned[colmap[comm_col]])
            cleaned[colmap[comm_col]] = clean_whitespace(cleaned[colmap[comm_col]])
    
    # Remove illogical ages - handle boolean values safely
    if 'Age' in cleaned.columns:
        # Convert to numeric first to avoid boolean comparison issues
        age_numeric = pd.to_numeric(cleaned['Age'], errors='coerce')
        valid_ages = (age_numeric > 0) & (age_numeric < 120) | age_numeric.isna()
        cleaned = cleaned[valid_ages]
    
    return cleaned 