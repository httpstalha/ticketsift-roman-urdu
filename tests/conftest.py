import pytest

from roman_urdu_ticket_classifier.config import default_dataset_path
from roman_urdu_ticket_classifier.data import load_tickets
from roman_urdu_ticket_classifier.service import train_classifier


@pytest.fixture(scope="session")
def rows():
    return load_tickets(default_dataset_path())


@pytest.fixture(scope="session")
def model(rows):
    return train_classifier(rows)
