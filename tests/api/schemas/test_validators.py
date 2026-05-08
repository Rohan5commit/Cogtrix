"""Tests for src/api/schemas/validators.py.

Test coverage for validate_password_complexity() — security-critical function
enforcing password policy. Zero coverage existed before this file.
"""

from __future__ import annotations

import pytest

from src.api.schemas.validators import validate_password_complexity


class TestPasswordComplexityValid:
    """Test valid passwords that should pass all checks."""

    def test_password_complexity_valid_password(self) -> None:
        """Password with all 4 character classes passes."""
        result = validate_password_complexity("P@ssw0rd")
        assert result == "P@ssw0rd"

    def test_password_complexity_valid_password_alternative(self) -> None:
        """Another valid password with different special char."""
        result = validate_password_complexity("Test!Password123")
        assert result == "Test!Password123"


class TestPasswordComplexityMissingLowercase:
    """Test rejection when lowercase letter is missing."""

    def test_password_complexity_missing_lowercase(self) -> None:
        """Password without lowercase raises ValueError."""
        with pytest.raises(ValueError, match="at least one lowercase letter"):
            validate_password_complexity("PASSWORD123!")

    def test_password_complexity_missing_lowercase_only_uppercase(self) -> None:
        """Uppercase-only password rejected."""
        with pytest.raises(ValueError, match="at least one lowercase letter"):
            validate_password_complexity("ABCDEF")

    def test_password_complexity_missing_lowercase_digit_special(self) -> None:
        """Digit + special only, no lowercase, rejected."""
        with pytest.raises(ValueError, match="at least one lowercase letter"):
            validate_password_complexity("123456!@")


class TestPasswordComplexityMissingUppercase:
    """Test rejection when uppercase letter is missing."""

    def test_password_complexity_missing_uppercase(self) -> None:
        """Password without uppercase raises ValueError."""
        with pytest.raises(ValueError, match="at least one uppercase letter"):
            validate_password_complexity("password123!")

    def test_password_complexity_missing_uppercase_only_lowercase(self) -> None:
        """Lowercase-only password rejected."""
        with pytest.raises(ValueError, match="at least one uppercase letter"):
            validate_password_complexity("abcdef")

    def test_password_complexity_missing_uppercase_digit_special(self) -> None:
        """Digit + special only, no uppercase, rejected (fails on lowercase first)."""
        with pytest.raises(ValueError, match="at least one lowercase letter"):
            validate_password_complexity("123456!@")


class TestPasswordComplexityMissingDigit:
    """Test rejection when digit is missing."""

    def test_password_complexity_missing_digit(self) -> None:
        """Password without digit raises ValueError."""
        with pytest.raises(ValueError, match="at least one digit"):
            validate_password_complexity("Password!")

    def test_password_complexity_missing_digit_only_letters(self) -> None:
        """Letters-only password rejected."""
        with pytest.raises(ValueError, match="at least one digit"):
            validate_password_complexity("Password")

    def test_password_complexity_missing_digit_special_only(self) -> None:
        """Special-only password rejected (fails on lowercase first)."""
        with pytest.raises(ValueError, match="at least one lowercase letter"):
            validate_password_complexity("!@#$%^&*")


class TestPasswordComplexityMissingSpecial:
    """Test rejection when special character is missing."""

    def test_password_complexity_missing_special(self) -> None:
        """Password without special char raises ValueError."""
        with pytest.raises(ValueError, match="at least one special character"):
            validate_password_complexity("Password123")

    def test_password_complexity_missing_special_only_letters(self) -> None:
        """Letters-only password rejected (fails on digit first)."""
        with pytest.raises(ValueError, match="at least one digit"):
            validate_password_complexity("Password")

    def test_password_complexity_missing_special_only_digits(self) -> None:
        """Digits-only password rejected (fails on lowercase first)."""
        with pytest.raises(ValueError, match="at least one lowercase letter"):
            validate_password_complexity("123456")


class TestPasswordComplexityEmptyString:
    """Test rejection of empty string."""

    def test_password_complexity_empty_string(self) -> None:
        """Empty string raises ValueError (first check: no lowercase)."""
        with pytest.raises(ValueError, match="at least one lowercase letter"):
            validate_password_complexity("")


class TestPasswordComplexityUnicode:
    """Test handling of unicode characters."""

    def test_password_complexity_unicode_special_chars(self) -> None:
        """Unicode special chars still need ASCII lowercase/digit (regex only)."""
        with pytest.raises(ValueError, match="at least one digit"):
            validate_password_complexity("Pässwörd!你好")

    def test_password_complexity_unicode_lowercase_only(self) -> None:
        """Cyrillic lowercase-only rejected (no ASCII lowercase)."""
        with pytest.raises(ValueError, match="at least one lowercase letter"):
            validate_password_complexity("паспорт")

    def test_password_complexity_unicode_mixed_valid(self) -> None:
        """Cyrillic + ASCII digit + special passes (has ASCII lowercase 'l')."""
        result = validate_password_complexity("Pаrlоль123!")
        assert result == "Pаrlоль123!"
