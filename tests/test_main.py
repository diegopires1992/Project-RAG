import main


class FakeDoc:
    def __init__(self, page_content):
        self.page_content = page_content


class FakePrompt:
    def invoke(self, values):
        assert values["question"] == "What is RAG?"
        assert "chunk one" in values["knowledge_base"]
        return "PROMPT_VALUE"


class FakePromptTemplate:
    @staticmethod
    def from_template(_template):
        return FakePrompt()


def test_ask_question_no_results(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda _: "What is RAG?")

    class FakeDb:
        def similarity_search_with_relevance_scores(self, _question, k):
            assert k == 4
            return []

    monkeypatch.setattr(main, "OpenAIEmbeddings", lambda: object())
    monkeypatch.setattr(main, "Chroma", lambda **_kwargs: FakeDb())

    main.ask_question()

    output = capsys.readouterr().out
    assert "Could not find relevant information" in output


def test_ask_question_success(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda _: "What is RAG?")

    class FakeDb:
        def similarity_search_with_relevance_scores(self, _question, k):
            assert k == 4
            return [
                (FakeDoc("chunk one"), 0.95),
                (FakeDoc("chunk two"), 0.92),
            ]

    class FakeModel:
        def invoke(self, prompt_value):
            assert prompt_value == "PROMPT_VALUE"

            class Response:
                content = "Generated answer"

            return Response()

    monkeypatch.setattr(main, "OpenAIEmbeddings", lambda: object())
    monkeypatch.setattr(main, "Chroma", lambda **_kwargs: FakeDb())
    monkeypatch.setattr(main, "ChatPromptTemplate", FakePromptTemplate)
    monkeypatch.setattr(main, "ChatOpenAI", lambda: FakeModel())

    main.ask_question()

    output = capsys.readouterr().out
    assert "AI response: Generated answer" in output
