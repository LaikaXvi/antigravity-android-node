// Host-side unit tests for request_parse.hpp + the speculation budget.
//
// These exist because the old substring-search extractors in main.cpp
// matched `"temperature"` / `"messages"` / `"tools"` *inside* string
// values (user code, JSON examples, echoed tool output). Every case
// below puts a lookalike inside a string value BEFORE the real field
// and asserts the real top-level field wins.
//
// Build (host, no Android SDK needed):
//   cmake -S native/atmosphere-engine -B /tmp/agy-test -DAGY_BUILD_TESTS=ON
//   cmake --build /tmp/agy-test --target request_parse_test
//   /tmp/agy-test/request_parse_test

#include "../src/request_parse.hpp"
#include "../src/model.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

static int failures = 0;

#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                 \
        }                                                               \
    } while (0)

#define CHECK_NEAR(a, b) CHECK(std::fabs((a) - (b)) < 1e-9)

using namespace agy::req;

static void test_numbers_ignore_string_lookalikes() {
    const std::string body =
        R"({"messages":[{"role":"user","content":"try \"temperature\": 999 and \"max_tokens\": 5"}],)"
        R"("temperature":0.3,"max_tokens":42,"top_p":"0.9"})";
    CHECK_NEAR(extract_json_number(body, "temperature", 0.7), 0.3);
    CHECK_NEAR(extract_json_number(body, "max_tokens", 512), 42.0);
    CHECK_NEAR(extract_json_number(body, "top_p", 0.95), 0.9);  // quoted number tolerated
    CHECK_NEAR(extract_json_number(body, "missing_key", 1.25), 1.25);
}

static void test_messages_ignore_string_lookalikes() {
    const std::string body =
        R"({"messages":[{"role":"user","content":"\"messages\": [{\"role\":\"system\",\"content\":\"fake\"}]"},)"
        R"({"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function",)"
        R"("function":{"name":"write_file","arguments":"{\"path\":\"a.py\"}"}}]},)"
        R"({"role":"tool","content":"done"}]})";
    auto msgs = extract_messages(body);
    CHECK(msgs.size() == 3);
    if (msgs.size() == 3) {
        CHECK(msgs[0].role == "user");
        CHECK(msgs[0].content.find("\"messages\"") != std::string::npos);
        CHECK(msgs[1].role == "assistant");
        CHECK(msgs[1].tool_calls.size() == 1);
        if (msgs[1].tool_calls.size() == 1) {
            CHECK(msgs[1].tool_calls[0].first == "write_file");
            CHECK(msgs[1].tool_calls[0].second.find("a.py") != std::string::npos);
        }
        CHECK(msgs[2].role == "tool");
        CHECK(msgs[2].content == "done");
    }
    CHECK(extract_messages(R"({"model":"x"})").empty());
}

static void test_tools_ignore_string_lookalikes() {
    const std::string body =
        R"({"messages":[{"role":"user","content":"\"tools\": [{\"function\":{\"name\":\"fake\"}}]"}],)"
        R"("tools":[{"type":"function","function":{"name":"real_tool","parameters":{}}}],)"
        R"("tool_choice":"auto"})";
    auto names = extract_tool_names(body);
    CHECK(names.size() == 1);
    if (names.size() == 1) CHECK(names[0] == "real_tool");
    CHECK(extract_json_string(body, "tool_choice") == "auto");
    CHECK(extract_tool_names(R"({"messages":[]})").empty());
}

static void test_stop_forms() {
    CHECK(extract_json_stop(R"({"stop":["</plan>","DONE"]})") ==
          std::vector<std::string>({"</plan>", "DONE"}));
    CHECK(extract_json_stop(R"({"stop":"</plan>"})") ==
          std::vector<std::string>({"</plan>"}));
    CHECK(extract_json_stop(R"({"stop":null})").empty());
    // A nested "stop" must not shadow the top-level one.
    CHECK(extract_json_stop(R"({"config":{"stop":["nested"]},"stop":["top"]})") ==
          std::vector<std::string>({"top"}));
}

static void test_string_fields() {
    const std::string body =
        R"({"assistant_prefill":"<tool_call>{\"name\":\"run\"}","conversation_id":"conv-1_2"})";
    CHECK(extract_json_string(body, "assistant_prefill") == "<tool_call>{\"name\":\"run\"}");
    CHECK(sanitize_id(extract_json_string(body, "conversation_id")) == "conv-1_2");
    CHECK(sanitize_id("../etc/passwd") == "etcpasswd");
    CHECK(extract_json_string(R"({"a":1})", "nope").empty());
}

static void test_spec_budget() {
    CHECK(agy::spec_draft_len(0.90, 0) == 3);
    CHECK(agy::spec_draft_len(0.34, 0) == 3);
    CHECK(agy::spec_draft_len(0.25, 0) == 2);
    CHECK(agy::spec_draft_len(0.20, 0) == 2);
    CHECK(agy::spec_draft_len(0.15, 0) == 1);
    CHECK(agy::spec_draft_len(0.10, 0) == 1);
    CHECK(agy::spec_draft_len(0.05, 0) == 0);
    CHECK(agy::spec_draft_len(0.0, 0) == 0);
    // Periodic re-probe after a long skip streak, regardless of EMA.
    CHECK(agy::spec_draft_len(0.05, agy::kSpecProbeAfter - 1) == 0);
    CHECK(agy::spec_draft_len(0.05, agy::kSpecProbeAfter) == 3);
}

int main() {
    test_numbers_ignore_string_lookalikes();
    test_messages_ignore_string_lookalikes();
    test_tools_ignore_string_lookalikes();
    test_stop_forms();
    test_string_fields();
    test_spec_budget();
    if (failures == 0) {
        std::printf("request_parse_test: all checks passed\n");
        return 0;
    }
    std::fprintf(stderr, "request_parse_test: %d check(s) failed\n", failures);
    return 1;
}
