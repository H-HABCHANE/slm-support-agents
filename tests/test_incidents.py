import numpy as np
import pytest

from support_agent.incidents import IncidentIndex, Ticket, clean, duplicate_groups, signature, tokens

LOG = """java.lang.NullPointerException: null
    at java.util.HashMap.get(HashMap.java:12)
    at org.apache.hadoop.yarn.server.NodeManager.start(NodeManager.java:101)
    at org.apache.hadoop.yarn.server.Main.main(Main.java:7)"""


def ticket(key, summary, created, resolved=None, **kw):
    return Ticket(key, summary, created=created, resolved=resolved, **kw)


@pytest.fixture
def tickets():
    return [
        ticket("A-1", "Disk full on datanode", 1, 2, components=["datanode"]),
        ticket("A-2", "Service crash at startup", 1, 3, description=LOG, components=["nodemanager"]),
        ticket("A-3", "Service crash at startup again", 1, 50, components=["scheduler"]),
        ticket("A-4", "Service crash still open", 1, None),
        ticket("A-5", "Service crash future", 20, 21),
    ]


def test_signature_keeps_errors_and_application_methods():
    assert signature(LOG) == ["NullPointerException", "NodeManager.start", "Main.main"]
    assert signature("nothing special") == []


def test_ticket_numbers_and_links_are_removed():
    assert "HDFS" not in clean("Duplicate of HDFS-123, see https://x.org/HDFS-123")


def test_identifiers_are_split():
    assert {"nodemanager", "node", "manager"} <= set(tokens("NodeManager"))


def test_only_tickets_resolved_before_are_visible(tickets):
    index = IncidentIndex(tickets)
    query = ticket("Q", "Service crash", 10)
    assert {index.tickets[i].key for i, _ in index.rank(query, "keywords")} == {"A-1", "A-2"}
    seen = {index.tickets[i].key for i, _ in index.rank(query, "keywords", resolved_only=False)}
    assert seen == {"A-1", "A-2", "A-3", "A-4"}


def test_same_stack_trace_is_found_and_explained(tickets):
    match = IncidentIndex(tickets).search(ticket("Q", "Unknown failure", 10, description=LOG), "keywords")[0]
    assert match.ticket.key == "A-2"
    assert match.shared == ["NullPointerException", "NodeManager.start", "Main.main"]


def test_fusion_uses_both_rankings(tickets):
    vectors = np.eye(5, dtype=np.float32)
    index = IncidentIndex(tickets, vectors, embed=lambda _: vectors[0])
    query = ticket("Q", "Service crash", 10)
    assert index.search(query, "vectors")[0].ticket.key == "A-1"
    assert index.search(query, "keywords")[0].ticket.key == "A-2"
    assert {m.ticket.key for m in index.search(query, "fusion")} == {"A-1", "A-2"}


def test_components_come_from_closest_tickets(tickets):
    assert IncidentIndex(tickets).suggest_components(ticket("Q", "Service crash", 10), "keywords")[0] == "nodemanager"


def test_no_past_ticket_gives_no_result(tickets):
    index = IncidentIndex(tickets)
    assert index.search(ticket("Q", "Service crash", 0), "keywords") == []
    assert index.suggest_components(ticket("Q", "Service crash", 0), "keywords") == []


def test_duplicates_are_transitive():
    a, b, c, d = (ticket(k, k, 0) for k in "abcd")
    b.duplicates, c.duplicates = ["a"], ["a", "absent"]
    groups = duplicate_groups([a, b, c, d])
    assert groups["b"] == {"a", "c"} and groups["d"] == set()
