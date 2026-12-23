package com.laikaxvi.atmosphere

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class ConversationalHarnessTest {

    @get:Rule
    val tmpDir = TemporaryFolder()

    private fun priorTurnWriting(filePath: String, assistantReply: String = "Created $filePath."): JSONArray {
        return JSONArray()
            .put(JSONObject().put("role", "user").put("content", "Create $filePath"))
            .put(
                JSONObject()
                    .put("role", "assistant")
                    .put("content", assistantReply)
                    .put(
                        "tools",
                        JSONArray().put(
                            JSONObject()
                                .put("name", "write_file")
                                .put("args", JSONObject().put("path", filePath))
                                .put("output", "Wrote $filePath (+12/-0 lines) · syntax OK")
                        )
                    )
            )
    }

    @Test
    fun pureChatAndConceptualDoNotForceTools() {
        val ws = tmpDir.root
        for (msg in listOf("Hello?", "Hi!", "Thanks!", "Cool, got it.", "How are you?")) {
            val plan = ConversationalHarness.analyze(msg, null, ws)
            assertEquals("Expected PURE_CHAT for: $msg", ConversationalHarness.IntentKind.PURE_CHAT, plan.kind)
            assertFalse("Should not force prefill for: $msg", plan.forceInitialPrefill)
            assertFalse("Should not need tools for: $msg", plan.needsTools)
        }

        for (msg in listOf("Write me a short poem about rain", "Tell me a joke", "Explain how recursion works")) {
            val plan = ConversationalHarness.analyze(msg, null, ws)
            assertEquals("Expected CONCEPTUAL_CREATIVE for: $msg", ConversationalHarness.IntentKind.CONCEPTUAL_CREATIVE, plan.kind)
            assertFalse("Should not force prefill for: $msg", plan.forceInitialPrefill)
        }
    }

    @Test
    fun capabilitiesQuestionsRemainFastPlainText() {
        val ws = tmpDir.root
        val toolsQ = ConversationalHarness.analyze("What are your current tools?", null, ws)
        assertEquals(ConversationalHarness.IntentKind.TOOL_LIST_QUESTION, toolsQ.kind)
        assertFalse(toolsQ.forceInitialPrefill)

        val npmQ = ConversationalHarness.analyze("Can you use npm to install a package?", null, ws)
        assertEquals(ConversationalHarness.IntentKind.RUNTIME_CAPABILITY_QUESTION, npmQ.kind)
        assertFalse(npmQ.forceInitialPrefill)
    }

    @Test
    fun exactScreenshotScenario_CreateThenVerifyRun() {
        val ws = tmpDir.root
        // Turn 1: "Create a test python file"
        val plan1 = ConversationalHarness.analyze("Create a test python file", null, ws)
        assertEquals(ConversationalHarness.IntentKind.CREATE_OR_BUILD_CODE, plan1.kind)
        assertTrue(plan1.forceInitialPrefill)
        assertEquals("<write_file path=\"", plan1.initialPrefill)
        assertTrue(plan1.preferAutoVerifyWrite)
        assertTrue(plan1.initialPlanSteps.size >= 2)

        // Simulate test.py written on disk + prior turn with vacuous reply
        File(ws, "test.py").writeText("def greet():\n    print('Hello!')\n\nif __name__ == '__main__':\n    greet()\n")
        val prior = priorTurnWriting("test.py", "Here's the output, ready for your evaluation!")

        // Turn 2: "Will that actually run?" -> MUST run python3 test.py, NOT echo!
        val plan2 = ConversationalHarness.analyze("Will that actually run?", prior, ws)
        assertEquals(ConversationalHarness.IntentKind.VERIFY_OR_RUN_ACTIVE, plan2.kind)
        assertEquals("test.py", plan2.activeFile)
        assertTrue(plan2.forceInitialPrefill)
        assertTrue(plan2.initialPrefill.contains("python3 test.py"))
        assertTrue(plan2.includeActiveFileContent)
    }

    @Test
    fun everydayConversationalBuildRequestsWithoutTechnicalJargon() {
        val ws = tmpDir.root
        val prompts = listOf(
            "Can you make something that converts Celsius to Fahrenheit?",
            "I need a quick script to count words in a text file",
            "Build me a simple password generator",
            "Let's make a little number guessing game",
            "Write a bash script that backs up my notes"
        )
        for (p in prompts) {
            val plan = ConversationalHarness.analyze(p, null, ws)
            assertEquals("Failed to classify as CREATE_OR_BUILD_CODE: $p", ConversationalHarness.IntentKind.CREATE_OR_BUILD_CODE, plan.kind)
            assertTrue("Should prefill <write_file for: $p", plan.initialPrefill.startsWith("<write_file path="))
            assertTrue("Should enable auto-verify for: $p", plan.preferAutoVerifyWrite)
        }
    }

    @Test
    fun everydayFollowUpModificationsTargetActiveFileWithoutClobberingNewBuilds() {
        val ws = tmpDir.root
        File(ws, "test.py").writeText("print('hi')\n")
        val prior = priorTurnWriting("test.py")

        val followUps = listOf(
            "Can you add a small function to it that says hello into the console?",
            "Actually make it ask for my name first and greet me",
            "Can you add error handling so it doesn't crash?",
            "Make it handle negative numbers too",
            "That's broken, fix it",
            "A python function silly"
        )
        for (p in followUps) {
            val plan = ConversationalHarness.analyze(p, prior, ws)
            assertEquals("Expected MODIFY_ACTIVE_CODE for: $p", ConversationalHarness.IntentKind.MODIFY_ACTIVE_CODE, plan.kind)
            assertEquals("test.py", plan.activeFile)
            assertEquals("<write_file path=\"test.py\">\n", plan.initialPrefill)
            assertTrue(plan.includeActiveFileContent)
        }

        // Brand-new script request in the SAME conversation must NOT clobber test.py!
        val newScript = ConversationalHarness.analyze("Now make a script that converts Celsius to Fahrenheit", prior, ws)
        assertEquals(ConversationalHarness.IntentKind.CREATE_OR_BUILD_CODE, newScript.kind)
        assertEquals("<write_file path=\"", newScript.initialPrefill)
    }

    @Test
    fun everydayLanguageSwitchCreatesNewExtensionInsteadOfOverwriting() {
        val ws = tmpDir.root
        File(ws, "converter.py").writeText("print(32)\n")
        val prior = priorTurnWriting("converter.py")

        val plan = ConversationalHarness.analyze("Turn that into a bash script instead", prior, ws)
        assertEquals(ConversationalHarness.IntentKind.CREATE_OR_BUILD_CODE, plan.kind)
        assertEquals("<write_file path=\"converter.sh\">\n", plan.initialPrefill)
        assertTrue(plan.includeActiveFileContent)
    }

    @Test
    fun everydayInspectionAndVerificationPhrasings() {
        val ws = tmpDir.root
        File(ws, "backup.sh").writeText("#!/usr/bin/env bash\necho ok\n")
        val prior = priorTurnWriting("backup.sh")

        val runQ = ConversationalHarness.analyze("Does it actually work?", prior, ws)
        assertEquals(ConversationalHarness.IntentKind.VERIFY_OR_RUN_ACTIVE, runQ.kind)
        assertTrue(runQ.initialPrefill.contains("bash backup.sh"))

        val inspectQ = ConversationalHarness.analyze("Show me what you wrote", prior, ws)
        assertEquals(ConversationalHarness.IntentKind.INSPECT_FILE, inspectQ.kind)
        assertTrue(inspectQ.initialPrefill.contains("backup.sh"))
    }

    @Test
    fun parsesWriteFileAndEditFileTagsCleanlyWithoutJsonEscaping() {
        val raw = """
            <write_file path="temp_conv.py">
            ```python
            #!/usr/bin/env python3
            def c_to_f(c: float) -> float:
                return c * 9.0 / 5.0 + 32.0

            if __name__ == "__main__":
                for c in [0, 20, 100]:
                    print(f"{c}C = {c_to_f(c):.1f}F")
            ```
            </write_file>
        """.trimIndent()
        val parsed = ConversationalHarness.parseCodeTagCalls(raw)
        assertEquals(1, parsed.size)
        assertEquals("write_file", parsed[0].first)
        assertEquals("temp_conv.py", parsed[0].second.getString("path"))
        val body = parsed[0].second.getString("content")
        assertFalse("Should strip outer markdown fences", body.contains("```"))
        assertTrue(body.contains("def c_to_f(c: float) -> float:"))
        assertTrue(body.contains("print(f\"{c}C = {c_to_f(c):.1f}F\")"))

        val editRaw = """
            <edit_file path="temp_conv.py">
            <target>
            for c in [0, 20, 100]:
            </target>
            <replacement>
            for c in [-40, 0, 20, 100]:
            </replacement>
            </edit_file>
        """.trimIndent()
        val parsedEdit = ConversationalHarness.parseCodeTagCalls(editRaw)
        assertEquals(1, parsedEdit.size)
        assertEquals("edit_file", parsedEdit[0].first)
        assertEquals("for c in [0, 20, 100]:", parsedEdit[0].second.getString("target"))
        assertEquals("for c in [-40, 0, 20, 100]:", parsedEdit[0].second.getString("replacement"))
    }

    @Test
    fun detectsEmptyStubsEchoLoopsAndSafetyGuards() {
        assertTrue(ConversationalHarness.isEmptyOrCommentOnlyCode("test.py", "# TODO: implement\npass\n"))
        assertFalse(ConversationalHarness.isEmptyOrCommentOnlyCode("test.py", "print('hello')\n"))
        assertFalse(ConversationalHarness.isEmptyOrCommentOnlyCode("notes.txt", ""))

        assertFalse(ConversationalHarness.isSafeToAutoVerify("srv.py", "while True:\n    pass\n"))
        assertFalse(ConversationalHarness.isSafeToAutoVerify("clean.sh", "rm -rf /\n"))
        assertTrue(ConversationalHarness.isSafeToAutoVerify("calc.py", "print(2 + 2)\n"))

        assertTrue(ConversationalHarness.scriptUsesInteractiveStdin("ask.py", "name = input('Name: ')\nprint(name)\n"))
        assertFalse(ConversationalHarness.scriptUsesInteractiveStdin("ask.py", "try:\n    name = input()\nexcept EOFError:\n    name = 'World'\n"))

        assertTrue(
            ConversationalHarness.isDegenerateEchoReply(
                candidate = "Here's the output, ready for your evaluation!\n\nWill that actually run?",
                userText = "Will that actually run?",
                lastAssistantText = "Here's the output, ready for your evaluation!"
            )
        )
        assertFalse(
            ConversationalHarness.isDegenerateEchoReply(
                candidate = "Yes, I ran python3 test.py and it exited with code 0 printing Hello, World!",
                userText = "Will that actually run?",
                lastAssistantText = "I created test.py with a greeting function."
            )
        )
    }

    @Test
    fun directActionsRunWithoutModelRound() {
        val ws = tmpDir.root
        File(ws, "bin").mkdirs()
        File(ws, "notes.txt").writeText("hello\n")

        val listPlan = ConversationalHarness.analyze("Can you list the files in /workspace?", null, ws)
        assertEquals(ConversationalHarness.IntentKind.LIST_OR_SEARCH_WORKSPACE, listPlan.kind)
        val listAct = ConversationalHarness.directActionFor(listPlan, "Can you list the files in /workspace?", ws)
        assertNotNull(listAct)
        assertEquals("list_dir", listAct!!.tool)
        assertEquals("", listAct.args.getString("path"))
        assertTrue(listAct.deterministicReply)

        val binPlan = ConversationalHarness.analyze("What files are in the bin folder?", null, ws)
        val binAct = ConversationalHarness.directActionFor(binPlan, "What files are in the bin folder?", ws)
        assertEquals("bin", binAct?.args?.getString("path"))

        File(ws, "test.py").writeText("print('Hello!')\n")
        val prior = priorTurnWriting("test.py")
        val verifyPlan = ConversationalHarness.analyze("Will that actually run?", prior, ws)
        val verifyAct = ConversationalHarness.directActionFor(verifyPlan, "Will that actually run?", ws)
        assertEquals("run_command", verifyAct?.tool)
        assertEquals("python3 test.py", verifyAct?.args?.getString("command"))
        assertTrue(verifyAct!!.fixOnFailure)

        // Interactive scripts are left to the model so it can pipe realistic input
        File(ws, "ask.py").writeText("name = input('Name: ')\nprint(name)\n")
        val askPlan = ConversationalHarness.analyze("Run ask.py", null, ws)
        assertNull(ConversationalHarness.directActionFor(askPlan, "Run ask.py", ws))
    }

    @Test
    fun extractsExplicitShellCommandsOnly() {
        assertEquals("ls -la", ConversationalHarness.extractShellCommand("run ls -la"))
        assertEquals("pip list", ConversationalHarness.extractShellCommand("Can you execute `pip list` for me?"))
        assertEquals("uname -a", ConversationalHarness.extractShellCommand("please run uname -a"))
        assertNull(ConversationalHarness.extractShellCommand("run python"))
        assertNull(ConversationalHarness.extractShellCommand("run it"))
        assertNull(ConversationalHarness.extractShellCommand("Can you run my tests later?"))
    }

    @Test
    fun formatsDirectRepliesFromRealToolOutput() {
        val list = ConversationalHarness.formatDirectReply(
            "list_dir", JSONObject().put("path", ""), true,
            "Directory: /data/ws\nagy_users.json (143 B)\nbin ([DIR])\ntest.py (2048 B)",
            ConversationalHarness.IntentKind.LIST_OR_SEARCH_WORKSPACE
        )
        assertTrue(list.contains("3 items"))
        assertTrue(list.contains("- `bin/`"))
        assertTrue(list.contains("- `test.py` — 2.0 KB"))

        val run = ConversationalHarness.formatDirectReply(
            "run_command", JSONObject().put("command", "python3 test.py"), true,
            "Exit code 0\nHello!", ConversationalHarness.IntentKind.VERIFY_OR_RUN_ACTIVE
        )
        assertTrue(run.startsWith("Yes — `python3 test.py` runs cleanly"))
        assertTrue(run.contains("Hello!"))
        assertFalse(run.contains("Exit code 0\n"))

        val fail = ConversationalHarness.formatDirectReply(
            "run_command", JSONObject().put("command", "python3 bad.py"), false,
            "Command failed (exit code 1):\nNameError: name 'x' is not defined", ConversationalHarness.IntentKind.RUN_SHELL_COMMAND
        )
        assertTrue(fail.contains("exit code 1"))
        assertTrue(fail.contains("NameError"))
    }

    @Test
    fun groundedSummaryReflectsOnlyWhatActuallyRan() {
        val ws = tmpDir.root
        File(ws, "test.py").writeText("def greet():\n    print('Hello!')\n\ngreet()\n")
        val tools = JSONArray()
            .put(JSONObject().put("name", "write_file").put("status", "done").put("args", JSONObject().put("path", "test.py")).put("output", "Wrote test.py (+4/-0 lines) · syntax OK"))
            .put(JSONObject().put("name", "run_command").put("status", "done").put("args", JSONObject().put("command", "python3 test.py")).put("output", "Exit code 0\nHello!"))
        val summary = ConversationalHarness.buildGroundedSummary(tools, ws, isModify = false)
        assertTrue(summary.startsWith("Created `test.py` (4 lines) with `greet`"))
        assertTrue(summary.contains("verified it runs with `python3 test.py`"))
        assertTrue(summary.contains("Hello!"))

        // Exact screenshot failure: final reply re-hashed the previous listing instead of describing test.py
        val prevListing = "Okay, here's the list of files in /workspace:\n- agy_conversations.json (165503 B)\n- agy_node_id.txt (15 B)\n- agy_users.json (143 B)\n- bin ([DIR])"
        val echoed = "Here's the list of files in /workspace:\n- agy_conversations.json (165503 B)\n- agy_node_id.txt (15 B)\n- agy_users.json (143 B)\n- bin ([DIR])"
        assertFalse(ConversationalHarness.isGroundedFinalReply(echoed, "Can you create a file called test.py?", prevListing, tools))
        assertTrue(ConversationalHarness.isGroundedFinalReply("I created test.py and it printed Hello!", "Can you create a file called test.py?", prevListing, tools))

        // Claims about files that were never touched are rejected
        assertFalse(ConversationalHarness.isGroundedFinalReply("I've created app.py and config.json for you.", "make an app", null, tools))
    }

    @Test
    fun repairsFlattenedPythonIndentationFromScreenshot() {
        val broken = "def say_hello():\nprint(\"hello\")\n\nsay_hello()\n"
        assertTrue(ConversationalHarness.looksFlattenedPython(broken))
        val cands = ConversationalHarness.pythonRepairCandidates(broken)
        assertTrue(cands.isNotEmpty())
        assertEquals("def say_hello():\n    print(\"hello\")\n\nsay_hello()\n", cands.first { it.contains("    print") })

        val branchy = "def sign(x):\nif x > 0:\nreturn \"pos\"\nelif x < 0:\nreturn \"neg\"\nelse:\nreturn \"zero\"\n\nif __name__ == \"__main__\":\nprint(sign(5))\n"
        val fixed = ConversationalHarness.reindentPython(branchy, resetOnBlankLine = true)
        assertEquals(
            "def sign(x):\n    if x > 0:\n        return \"pos\"\n    elif x < 0:\n        return \"neg\"\n    else:\n        return \"zero\"\n\nif __name__ == \"__main__\":\n    print(sign(5))\n",
            fixed
        )

        val cls = "class Greeter:\ndef __init__(self, name):\nself.name = name\ndef hi(self):\nprint(self.name)\n"
        val fixedCls = ConversationalHarness.reindentPython(cls, resetOnBlankLine = true)
        assertTrue(fixedCls.contains("\n    def __init__(self, name):\n        self.name = name\n    def hi(self):\n        print(self.name)"))

        // Correctly indented code is not flagged
        assertFalse(ConversationalHarness.looksFlattenedPython("def f():\n    return 1\n"))
    }

    @Test
    fun stripsLeakedProseAndFencesAndClosesBashBlocks() {
        val leaked = "Here is the code:\n```python\nprint('hi')\n```\n"
        assertEquals("print('hi')\n", ConversationalHarness.stripNonCodeWrapper(leaked))

        val bash = "#!/usr/bin/env bash\nif [ -f notes.txt ]; then\necho found\n"
        assertTrue(ConversationalHarness.bashRepairCandidates(bash).any { it.trimEnd().endsWith("fi") })
    }

    @Test
    fun exploreDetectsLibrariesImportsCliAndWorkspaceFiles() {
        val ws = tmpDir.root
        File(ws, "sales.csv").writeText("date,amount\n2026-01-01,42.5\n")

        assertEquals(listOf("requests", "bs4"), ConversationalHarness.requestedPythonModules("Use requests and BeautifulSoup to scrape a page"))
        assertEquals(listOf("tabulate"), ConversationalHarness.requestedPythonModules("Make a script using tabulate package to format data"))
        assertFalse(ConversationalHarness.requestedPythonModules("Use json module and argparse").contains("json"))

        assertEquals(
            setOf("os", "requests", "bs4", "json"),
            ConversationalHarness.pythonImports("import os\nimport requests\nfrom bs4 import BeautifulSoup\nimport json, os.path\n").toSet()
        )
        assertEquals("beautifulsoup4", ConversationalHarness.pipNameFor("bs4"))
        assertEquals("requests", ConversationalHarness.missingModuleFromError("ModuleNotFoundError: No module named 'requests'"))
        assertEquals("Node.js", ConversationalHarness.requestedForeignRuntime("write a javascript file that adds numbers"))
        assertNull(ConversationalHarness.requestedForeignRuntime("write a python file"))

        assertEquals(listOf("curl", "jq", "sqlite3"), ConversationalHarness.requestedCliTools("Use curl, jq, and sqlite3 to parse that"))
        assertTrue(ConversationalHarness.cliFallbackFor("jq")!!.contains("python3 json module"))
        assertTrue(ConversationalHarness.cliFallbackFor("sqlite3")!!.contains("sqlite3 module"))
        assertTrue(ConversationalHarness.cliFallbackFor("curl")!!.contains("fetch_url"))

        val discovered = ConversationalHarness.discoverRelevantWorkspaceFiles("Write a python script to summarize my CSV data", ws)
        assertEquals(1, discovered.size)
        assertEquals("sales.csv", discovered[0].first)
        assertTrue(discovered[0].second.contains("date,amount"))

        val brief = ConversationalHarness.buildExploreBrief(
            ConversationalHarness.ExploreReport(
                availableClis = listOf("git"),
                missingClis = listOf("jq"),
                installedModules = listOf("rich"),
                unavailableModules = listOf("numpy"),
                foreignRuntime = null,
                matchedFiles = discovered
            )
        )
        assertTrue(brief.contains("[Explore & Strategy]"))
        assertTrue(brief.contains("Installed Python packages: rich"))
        assertTrue(brief.contains("Missing Python package: numpy -> install with `install_tool(name=\"numpy\", kind=\"pip\")`"))
        assertTrue(brief.contains("math, statistics and plain lists"))
        assertTrue(brief.contains("Missing CLI: jq -> install with `install_tool(name=\"jq\", kind=\"pkg\")`"))
        assertTrue(brief.contains("python3 json module"))
        assertTrue(brief.contains("[File preview: sales.csv]"))
        assertTrue(brief.contains("4-space indentation"))
    }

    @Test
    fun repairsMissingColonsPrintQuotesAndMalformedToolCalls() {
        val missingColon = "def say_hello()\n    print \"hi\"\nif True\n    print(\"ok\n"
        val printFixed = ConversationalHarness.repairSimplePythonPrintAndQuotes(missingColon)
        val colonFixed = ConversationalHarness.repairMissingPythonColons(printFixed)
        assertTrue(colonFixed.contains("def say_hello():"))
        assertTrue(colonFixed.contains("print(\"hi\")"))
        assertTrue(colonFixed.contains("if True:"))
        assertTrue(colonFixed.contains("print(\"ok\")"))

        // Combined colon + lost indentation repair
        val flatNoColon = "def greet(name)\nprint(f\"Hello {name}\")\ngreet(\"World\")\n"
        val cands = ConversationalHarness.pythonRepairCandidates(flatNoColon)
        assertTrue(cands.any { it.contains("def greet(name):\n    print(f\"Hello {name}\")\ngreet(\"World\")") })

        // Unescaped inner quotes inside JSON tool call
        val badCmd = """{"name":"run_command","arguments":{"command":"python3 -c "print('hi')""}}"""
        val repairedCmd = ConversationalHarness.repairMalformedToolJson(badCmd)
        assertNotNull(repairedCmd)
        assertEquals("run_command", repairedCmd!!.getString("name"))
        assertEquals("python3 -c \"print('hi')\"", repairedCmd.getJSONObject("arguments").getString("command"))

        // Truncated JSON missing closing quote & brace
        val trunc = """{"name":"list_dir","arguments":{"path":"notes"""
        val repairedTrunc = ConversationalHarness.repairMalformedToolJson(trunc)
        assertNotNull(repairedTrunc)
        assertEquals("notes", repairedTrunc!!.getJSONObject("arguments").getString("path"))

        // Lenient <write_file> attribute forms
        val altTags = """
            <write_file path=hello.py>
            print("hello")
            </write_file>
        """.trimIndent()
        val parsedAlt = ConversationalHarness.parseCodeTagCalls(altTags)
        assertEquals(1, parsedAlt.size)
        assertEquals("hello.py", parsedAlt[0].second.getString("path"))

        val fileAttrTag = """<write_file file="hi.py">
print("hi")
</write_file>"""
        val parsedFileAttr = ConversationalHarness.parseCodeTagCalls(fileAttrTag)
        assertEquals(1, parsedFileAttr.size)
        assertEquals("hi.py", parsedFileAttr[0].second.getString("path"))
    }

    @Test
    fun pipInstallAndUseDecomposesIntoExploreAndPythonRun() {
        val ws = tmpDir.root

        // Install + use in console -> Explore installs cowsay, model emits run_python with ASCII cow
        val installAndRun = ConversationalHarness.analyze(
            "can you use pip to install cowsay to print a cow in the console?",
            null,
            ws
        )
        assertEquals(ConversationalHarness.IntentKind.RUN_PYTHON_SNIPPET, installAndRun.kind)
        assertEquals(listOf("cowsay"), ConversationalHarness.requestedPythonModules("can you use pip to install cowsay to print a cow in the console?"))
        assertTrue(installAndRun.initialPlanSteps.first().first.contains("Install cowsay with pip"))
        assertTrue(installAndRun.initialPrefill.startsWith("<tool_call>{\"name\":\"run_python\""))

        // Pure pip install -> direct deterministic pip install command (never bare `pip`)
        val pureInstallPrompt = "can you use pip to install cowsay?"
        val purePlan = ConversationalHarness.analyze(pureInstallPrompt, null, ws)
        assertEquals(ConversationalHarness.IntentKind.RUN_SHELL_COMMAND, purePlan.kind)
        val directInstall = ConversationalHarness.directActionFor(purePlan, pureInstallPrompt, ws)
        assertNotNull(directInstall)
        assertEquals("run_command", directInstall!!.tool)
        assertEquals("pip install --prefer-binary --no-input cowsay", directInstall.args.getString("command"))

        // Generic capability questions still stay fast plain-text meta answers
        val genericPip = ConversationalHarness.analyze("Can you use pip to install a package?", null, ws)
        assertEquals(ConversationalHarness.IntentKind.RUNTIME_CAPABILITY_QUESTION, genericPip.kind)
        val genericNpm = ConversationalHarness.analyze("Can you use npm to install a package?", null, ws)
        assertEquals(ConversationalHarness.IntentKind.RUNTIME_CAPABILITY_QUESTION, genericNpm.kind)

        // Bare `pip` is rejected as an incomplete command, while explicit subcommands stay valid
        assertNull(ConversationalHarness.extractShellCommand("pip"))
        assertEquals("pip list", ConversationalHarness.extractShellCommand("Can you execute `pip list` for me?"))

        // Explore brief includes introspected callable APIs
        val apiBrief = ConversationalHarness.buildExploreBrief(
            ConversationalHarness.ExploreReport(
                installedModules = listOf("cowsay"),
                moduleApis = listOf("cowsay: cow(text), get_output_string(char, text)")
            )
        )
        assertTrue(apiBrief.contains("Module API — cowsay: cow(text), get_output_string(char, text)"))

        // Multi-step pip install + run_python preserves full multi-line ASCII output
        val asciiCow = "  _____\n| Moo! |\n  =====\n       \\\n        \\\n          ^__^\n          (oo)\\_______"
        val toolsLog = JSONArray()
            .put(JSONObject().put("name", "run_command").put("status", "done").put("args", JSONObject().put("command", "pip install --prefer-binary --no-input cowsay")).put("output", "Exit code 0\nSuccessfully installed cowsay-6.1"))
            .put(JSONObject().put("name", "run_python").put("status", "done").put("args", JSONObject().put("code", "import cowsay; cowsay.cow('Moo!')")).put("output", "Exit code 0\n$asciiCow"))
        val summary = ConversationalHarness.buildGroundedSummary(toolsLog, ws, isModify = false)
        assertTrue(summary.contains("Installed `cowsay` via `pip` and ran Python"))
        assertTrue(summary.contains("^__^"))
        assertTrue(summary.contains("(oo)\\_______"))
    }

    @Test
    fun stage1_adaptiveDepthAndEarlyAmbiguityDisambiguation() {
        val ws = tmpDir.root
        File(ws, "a.py").writeText("print('a')\n")
        File(ws, "b.py").writeText("print('b')\n")

        val chatPlan = ConversationalHarness.analyze("Hello!", null, ws)
        assertEquals(ConversationalHarness.SolveDepth.INSTANT, ConversationalHarness.classifySolveDepth(chatPlan, "Hello!", false))

        val listPlan = ConversationalHarness.analyze("List files in workspace", null, ws)
        assertEquals(ConversationalHarness.SolveDepth.DIRECT_TOOL, ConversationalHarness.classifySolveDepth(listPlan, "List files in workspace", true))

        val simpleBuild = ConversationalHarness.analyze("Create a script that prints hi", null, ws)
        assertEquals(ConversationalHarness.SolveDepth.STANDARD, ConversationalHarness.classifySolveDepth(simpleBuild, "Create a script that prints hi", false))

        val deepPrompt = "Build a sqlite database CLI app in notes_cli.py with unit tests in test_notes.py"
        val deepPlan = ConversationalHarness.analyze(deepPrompt, null, ws)
        assertEquals(ConversationalHarness.SolveDepth.DEEP_SYSTEMATIC, ConversationalHarness.classifySolveDepth(deepPlan, deepPrompt, false))

        // Early ambiguity disambiguation catches ambiguous mutations when 2+ workspace files exist
        val q = ConversationalHarness.checkWorkspaceAmbiguity("delete the script", null, null, ws)
        assertNotNull(q)
        assertTrue(q!!.contains("`a.py`"))
        assertTrue(q.contains("`b.py`"))

        // No ambiguity question if recent conversation file OR explicit filename exists
        assertNull(ConversationalHarness.checkWorkspaceAmbiguity("delete a.py", "a.py", null, ws))
        assertNull(ConversationalHarness.checkWorkspaceAmbiguity("fix the script", null, "a.py", ws))
    }

    @Test
    fun stage2_parsesStructuredPlanAndCompactsObservations() {
        val rawPlan = """
            <plan>
            1. Inspect existing schema in app.py
            2. Add unit tests in test_app.py
            3. Run python3 test_app.py to verify
            Verify: python3 test_app.py
            Re-plan if: unittest exits non-zero after first fix
            </plan>
        """.trimIndent()
        val parsed = ConversationalHarness.parseStructuredPlan(rawPlan)
        assertNotNull(parsed)
        assertEquals(3, parsed!!.steps.size)
        assertEquals(listOf("app.py", "test_app.py"), parsed.targetFiles)
        assertEquals("python3 test_app.py", parsed.verifyCommand)
        assertEquals(listOf("unittest exits non-zero after first fix"), parsed.replanTriggers)

        val huge = "head log line OK\n".repeat(120) +
            "AssertionError: mismatch at row 42\n" +
            "trailing summary line\n".repeat(45)
        val compacted = ConversationalHarness.compactToolObservation("run_command", huge, maxChars = 1200)
        assertTrue(compacted.length < huge.length)
        assertTrue(compacted.contains("AssertionError: mismatch at row 42"))
        assertTrue(compacted.contains("compacted"))
        assertTrue(compacted.contains("trailing summary line"))
    }

    @Test
    fun stage4_diagnosesRootCausesEscalatesReplanAndFixesUninvokedEntry() {
        val cliMissing = ConversationalHarness.diagnoseFailure(
            "run_command",
            JSONObject().put("command", "jq . data.json"),
            "Command failed (exit code 127):\n/system/bin/sh: jq: not found",
            attemptCount = 1
        )
        assertEquals(ConversationalHarness.FailureKind.MISSING_CLI, cliMissing.kind)
        assertFalse(cliMissing.shouldEscalateReplan)
        assertTrue(cliMissing.repairGuidance.contains("install_tool(name=\"jq\", kind=\"pkg\")"))

        val cliMissingRepeat = ConversationalHarness.diagnoseFailure(
            "run_command",
            JSONObject().put("command", "jq . data.json"),
            "Command failed (exit code 127):\n/system/bin/sh: jq: not found",
            attemptCount = 2
        )
        assertEquals(ConversationalHarness.FailureKind.MISSING_CLI, cliMissingRepeat.kind)
        assertTrue(cliMissingRepeat.shouldEscalateReplan)

        val wrongApi = ConversationalHarness.diagnoseFailure(
            "run_python",
            JSONObject().put("code", "import cowsay; cowsay.cowsay('hi')"),
            "Traceback:\nAttributeError: module 'cowsay' has no attribute 'cowsay'",
            attemptCount = 1
        )
        assertEquals(ConversationalHarness.FailureKind.WRONG_API_SIGNATURE, wrongApi.kind)
        assertFalse(wrongApi.shouldEscalateReplan)

        val attempt2 = ConversationalHarness.diagnoseFailure(
            "run_command",
            JSONObject().put("command", "python3 calc.py"),
            "AssertionError: expected 42",
            attemptCount = 2
        )
        assertEquals(ConversationalHarness.FailureKind.ASSERTION_OR_LOGIC, attempt2.kind)
        assertTrue(attempt2.shouldEscalateReplan)

        val noMainCall = "def say_hello():\n    print(\"hello\")\n"
        val repaired = ConversationalHarness.repairUninvokedPythonEntry(noMainCall)
        assertNotNull(repaired)
        assertTrue(repaired!!.contains("if __name__ == \"__main__\":\n    say_hello()"))

        // Scripts already invoked at top level or with __main__ stay untouched
        assertNull(ConversationalHarness.repairUninvokedPythonEntry("def say_hello():\n    print(\"hello\")\n\nsay_hello()\n"))
        assertNull(ConversationalHarness.repairUninvokedPythonEntry("def test_ok():\n    assert True\n"))
    }

    @Test
    fun stage5_learnedMemoryRetrievalAndGroundedProvenance() {
        val ws = tmpDir.root
        val mem = JSONObject()
            .put("moduleApis", JSONObject().put("cowsay", "cow(text), tux(text)").put("rich", "print(*objects)"))
            .put("stdlibFallbacks", JSONObject().put("numpy", "math, statistics and plain lists"))
        val hints = ConversationalHarness.formatLearnedMemoryHints("Use cowsay and numpy to draw stats", mem)
        assertEquals(2, hints.size)
        assertTrue(hints[0].contains("Learned API — cowsay: cow(text)"))
        assertTrue(hints[1].contains("Learned Android fallback — numpy -> math, statistics"))

        File(ws, "srv.py").writeText("def run():\n    while True:\n        pass\n")
        val tools = JSONArray().put(
            JSONObject().put("name", "write_file").put("status", "done").put("args", JSONObject().put("path", "srv.py")).put("output", "Wrote srv.py")
        )
        val summary = ConversationalHarness.buildGroundedSummary(
            tools, ws, isModify = false,
            replanNotes = listOf("CLI binary unavailable on Android PATH")
        )
        assertTrue(summary.contains("syntax verified; live run skipped"))
        assertTrue(summary.contains("Adapted strategy: CLI binary unavailable on Android PATH"))
    }

    @Test
    fun formatsPriorToolMemoryAndWorkspaceContext() {
        val ws = tmpDir.root
        File(ws, "test.py").writeText("def hello():\n    print('hi')\n\nhello()\n")
        val prior = priorTurnWriting("test.py")
        val mem = ConversationalHarness.formatPriorToolsMemory(prior.getJSONObject(1).getJSONArray("tools"))
        assertTrue(mem.contains("write_file(test.py)"))
        assertTrue(mem.contains("syntax OK"))

        val ctx = ConversationalHarness.buildWorkspaceContextBlock(
            workspaceDir = ws,
            activeFile = "test.py",
            includeListing = true,
            includeActiveFileContent = true
        )
        assertTrue(ctx.contains("[Workspace files:"))
        assertTrue(ctx.contains("[Active file: test.py"))
        assertTrue(ctx.contains("def hello():"))
    }

    @Test
    fun extensibleToolManagerRegistersManPagesShimsAndExecutesTools() {
        val ws = tmpDir.root
        val binDir = File(ws, "bin").apply { mkdirs() }
        val siteDir = File(ws, "site").apply { mkdirs() }
        val pyBin = File(binDir, "python3").apply { writeText("#!/system/bin/sh\necho py\n") }
        val agyBin = File(binDir, "agy").apply { writeText("#!/system/bin/sh\necho agy\n") }

        val mgr = ExtensibleToolManager(ws, pyBin, siteDir, binDir, agyBin)
        mgr.ensureBuiltinManPages()

        assertTrue(File(mgr.manDir, "agy.md").exists())
        assertTrue(File(mgr.manDir, "pip.md").exists())
        assertTrue(File(mgr.manDir, "python3.md").exists())
        assertTrue(File(mgr.manDir, "bash.md").exists())
        assertTrue(File(mgr.manDir, "man.md").exists())

        val (manOk, manOut) = mgr.readOrGenerateManPage("agy") { _, _ -> false to "not called" }
        assertTrue(manOk)
        assertTrue(manOut.contains("NAME"))

        val installArgs = JSONObject()
            .put("name", "greet_cli")
            .put("kind", "script")
            .put("source", "#!/system/bin/sh\necho \"hello \$1\"\n")
            .put("description", "Greets a user from .agents/bin")
            .put("usage", "greet_cli <name>")
        val (instOk, instOut) = mgr.installTool(installArgs) { _, _ -> true to "Exit code 0" }
        assertTrue(instOk)
        assertTrue(instOut.contains("greet_cli"))
        assertTrue(File(mgr.toolsDir, "greet_cli/tool.json").exists())
        assertTrue(File(mgr.agentBinDir, "greet_cli").exists())
        assertTrue(File(mgr.manDir, "greet_cli.md").exists())
        assertTrue(mgr.listInstalledToolsBrief().contains("greet_cli"))
        assertFalse(mgr.buildPtyShellPrefix().contains("man()"))
        assertFalse(mgr.buildPtyShellPrefix().contains("greet_cli()"))

        var capturedCmd = ""
        val (runOk, runOut) = mgr.runRegisteredTool("greet_cli", "world") { cmdArgs, _ ->
            capturedCmd = cmdArgs.joinToString(" ")
            true to "Exit code 0\nhello world"
        }
        assertTrue(runOk)
        assertTrue(runOut.contains("hello world"))
        assertTrue(capturedCmd.contains("greet_cli"))
    }

    @Test
    fun envFileAndPkgManagerInitializePathAndOnlineRepos() {
        val ws = tmpDir.root
        val homeDir = File(ws, "home").apply { mkdirs() }
        val binDir = File(ws, "bin").apply { mkdirs() }
        val siteDir = File(ws, "site").apply { mkdirs() }
        val pyBin = File(binDir, "python3").apply { writeText("#!/system/bin/sh\necho py\n") }
        val agyBin = File(binDir, "agy").apply { writeText("#!/system/bin/sh\necho agy\n") }
        val caCert = File(ws, "cacert.pem").apply { writeText("-----BEGIN CERTIFICATE-----\n") }

        val mgr = ExtensibleToolManager(ws, pyBin, siteDir, binDir, agyBin)
        mgr.ensureDefaultEnvAndPkgManager(homeDir, caCert)

        assertTrue(mgr.envFile.exists())
        assertTrue(File(homeDir, ".profile").exists())
        assertTrue(File(homeDir, ".bashrc").exists())
        assertFalse(File(mgr.agentBinDir, "pkg").exists())
        assertFalse(File(mgr.agentBinDir, "pacman").exists())
        assertFalse(File(mgr.agentBinDir, "pacman-key").exists())
        assertFalse(mgr.buildPtyShellPrefix().contains("pacman()"))
        assertFalse(mgr.buildPtyShellPrefix().contains("pacman-key()"))
        assertTrue(File(mgr.agentBinDir, "arch").exists())
        assertTrue(File(mgr.agentBinDir, "arch").readText().contains("--sysvipc"))
        assertTrue(File(mgr.manDir, "pkg.md").exists())
        assertTrue(File(mgr.manDir, "pacman.md").exists())
        assertTrue(File(mgr.manDir, "pacman-key.md").exists())
        assertTrue(File(mgr.manDir, "proot.md").exists())
        assertTrue(File(mgr.manDir, "arch.md").exists())
        assertTrue(File(mgr.pkgRootDir, "tmp").isDirectory)
        assertTrue(File(mgr.pacmanEtcDir, "pacman.conf").exists())
        assertTrue(File(mgr.pacmanEtcDir, "pacman.d/mirrorlist").exists())
        assertTrue(File(mgr.pacmanGnupgDir, "gpg.conf").exists())
        assertTrue(File(mgr.pacmanGnupgDir, "keyring.json").exists())
        assertTrue(File(mgr.pacmanDbDir, "sync").isDirectory)
        assertTrue(File(mgr.pacmanDbDir, "local").isDirectory)
        assertTrue(mgr.pacmanCacheDir.isDirectory)
        assertTrue(File(ws, "etc/pacman.conf").exists())
        assertTrue(File(ws, "etc/pacman.d/mirrorlist").exists())
        assertTrue(File(ws, "etc/os-release").exists())
        assertTrue(File(mgr.pkgRootDir, "etc/pacman.conf").exists())
        assertTrue(mgr.buildPtyShellPrefix().contains(mgr.envFile.absolutePath))

        mgr.envFile.appendText("export CUSTOM_TOOL_DIR=\"${ws.absolutePath}/custom\"\nexport PATH=\"\$CUSTOM_TOOL_DIR:\$PATH\"\n")
        val env = linkedMapOf("PATH" to "/system/bin")
        mgr.applyEnvFile(env)
        assertEquals("${ws.absolutePath}/custom", env["CUSTOM_TOOL_DIR"])
        assertTrue(env["PATH"]!!.contains("${ws.absolutePath}/custom"))
        assertTrue(env["PATH"]!!.contains(mgr.pkgBinDir.absolutePath))
        assertTrue(env["PATH"]!!.contains("/system/bin"))
        assertEquals("http://mirror.archlinuxarm.org/aarch64", env["PKG_REPO"])
        assertEquals(caCert.absolutePath, env["SSL_CERT_FILE"])
        assertEquals(File(mgr.pacmanEtcDir, "pacman.conf").absolutePath, env["PACMAN_CONF"])
        assertEquals(mgr.pacmanGnupgDir.absolutePath, env["GNUPGHOME"])

        val screen = ProotTerminalEmulator.TerminalScreenBuffer()
        val vtInput = "\u001B]0;arch@android\u0007\u001B[32mdownloading 50%\rdownloading 100%\u001B[0m\nhello\b!\n"
        screen.feed(vtInput.toCharArray(), vtInput.length)
        assertEquals("downloading 100%\nhell!\n", screen.render())
    }

    @Test
    fun cleanToolFallbackSuppressesRawTerminalJargon() {
        val ws = tmpDir.root
        val toolsLog = JSONArray()
            .put(
                JSONObject()
                    .put("name", "run_command")
                    .put("status", "done")
                    .put("args", JSONObject().put("command", "ls -la /workspace/music/; echo '---'"))
                    .put("output", "Exit code 0\ntotal 13151")
            )
            .put(
                JSONObject()
                    .put("name", "run_command")
                    .put("status", "error")
                    .put("args", JSONObject().put("command", "/workspace/ffmpeg-7.0.2-armhf-static/ffmpeg -version 2>&1 | head -2"))
                    .put("output", "Command failed (exit code 127):\n/bin/sh: /workspace/ffmpeg-7.0.2-armhf-static/ffmpeg: not found")
            )
            .put(
                JSONObject()
                    .put("name", "run_command")
                    .put("status", "error")
                    .put("args", JSONObject().put("command", "cd /workspace && ./.agents/bin/ffmpeg -version 2>&1 | head -3; echo \"EXIT: $?\""))
                    .put("output", "Command failed (exit code 127):\n/bin/sh: ./.agents/bin/ffmpeg: not found")
            )

        val grounded = ConversationalHarness.buildGroundedSummary(toolsLog, ws, isModify = false)
        assertTrue(grounded.isNotBlank())
        assertFalse(grounded.contains("Here's what I did"))
        assertFalse(grounded.contains("Ran `"))
        assertFalse(grounded.contains("/bin/sh:"))
        assertFalse(grounded.contains("ls -la"))

        val clean = ConversationalHarness.buildCleanToolFallback(toolsLog)
        assertEquals(grounded, clean)

        val allFailed = JSONArray().put(
            JSONObject()
                .put("name", "run_command")
                .put("status", "error")
                .put("args", JSONObject().put("command", "./.agents/bin/ffmpeg -version"))
                .put("output", "/bin/sh: ./.agents/bin/ffmpeg: not found")
        )
        val failFallback = ConversationalHarness.buildCleanToolFallback(allFailed)
        assertTrue(failFallback.contains("failed", ignoreCase = true))
        assertFalse(failFallback.contains("/bin/sh:"))
        assertFalse(failFallback.contains("ffmpeg"))
    }

    @Test
    fun diagnosesIncompatibleArmhfElfBinariesOnAarch64() {
        val ws = tmpDir.root
        val agentBin = File(ws, ".agents/bin").apply { mkdirs() }
        val armhfBin = File(agentBin, "ffmpeg")
        // Minimal 32-bit little-endian ARM (EM_ARM = 40 = 0x28) ELF header
        val armhfHdr = ByteArray(64)
        armhfHdr[0] = 0x7F
        armhfHdr[1] = 'E'.code.toByte()
        armhfHdr[2] = 'L'.code.toByte()
        armhfHdr[3] = 'F'.code.toByte()
        armhfHdr[4] = 1 // ELFCLASS32
        armhfHdr[5] = 1 // ELFDATA2LSB
        armhfHdr[18] = 40 // EM_ARM
        armhfBin.writeBytes(armhfHdr)

        assertTrue(ProotTerminalEmulator.isIncompatibleElfBinary(armhfBin))
        val diagAbs = ProotTerminalEmulator.diagnoseShellFailure(
            shellCmd = "/workspace/.agents/bin/ffmpeg -version",
            output = "Command failed (exit code 127):\n/bin/sh: /workspace/.agents/bin/ffmpeg: not found",
            workspaceDir = ws
        )
        assertTrue(diagAbs.contains("[Binary Diagnostic]"))
        assertTrue(diagAbs.contains("32-bit ARM (armhf/armv7)"))

        val diagRel = ProotTerminalEmulator.diagnoseShellFailure(
            shellCmd = "cd /workspace/.agents/bin && ./ffmpeg -version",
            output = "Command failed (exit code 127):\n/bin/sh: ./ffmpeg: not found",
            workspaceDir = ws
        )
        assertTrue(diagRel.contains("32-bit ARM (armhf/armv7)"))

        // Minimal 64-bit little-endian AArch64 (EM_AARCH64 = 183 = 0xB7) ELF header
        val aarch64Bin = File(agentBin, "good_tool")
        val aarch64Hdr = ByteArray(64)
        aarch64Hdr[0] = 0x7F
        aarch64Hdr[1] = 'E'.code.toByte()
        aarch64Hdr[2] = 'L'.code.toByte()
        aarch64Hdr[3] = 'F'.code.toByte()
        aarch64Hdr[4] = 2 // ELFCLASS64
        aarch64Hdr[5] = 1 // ELFDATA2LSB
        aarch64Hdr[18] = 183.toByte() // EM_AARCH64
        aarch64Bin.writeBytes(aarch64Hdr)

        assertFalse(ProotTerminalEmulator.isIncompatibleElfBinary(aarch64Bin))
        assertNull(ProotTerminalEmulator.inspectExecutableFile(aarch64Bin))
    }

    @Test
    fun patchesPacmanForProotAndQuarantinesIncompatibleBins() {
        val root = File(tmpDir.root, "rootfs").apply { mkdirs() }
        val etc = File(root, "etc").apply { mkdirs() }
        val pacConf = File(etc, "pacman.conf")
        pacConf.writeText(
            """
            [options]
            Architecture = auto
            CheckSpace
            DownloadUser = alpm
            SigLevel = Required DatabaseOptional
            LocalFileSigLevel = Optional

            [core]
            Include = /etc/pacman.d/mirrorlist
            """.trimIndent() + "\n"
        )

        assertTrue(ProotTerminalEmulator.patchPacmanForProot(root))
        val patched = pacConf.readText()
        assertTrue(patched.contains("DisableSandbox"))
        assertTrue(patched.contains("#CheckSpace"))
        assertTrue(patched.contains("#DownloadUser = alpm"))
        assertTrue(patched.contains("Architecture = aarch64"))
        assertTrue(patched.contains("SigLevel = Never"))

        val mirrorlist = File(root, "etc/pacman.d/mirrorlist")
        assertTrue(mirrorlist.exists())
        assertTrue(mirrorlist.readText().lines().count { it.startsWith("Server =") } >= 3)

        // Second pass is idempotent
        assertFalse(ProotTerminalEmulator.patchPacmanForProot(root))

        // Quarantine moves 32-bit armhf ELFs while keeping valid scripts and 64-bit aarch64 ELFs
        val agentBin = File(tmpDir.root, "agent_bin").apply { mkdirs() }
        val badArmhf = File(agentBin, "ffmpeg")
        val armhfHdr = ByteArray(64).apply {
            this[0] = 0x7F; this[1] = 'E'.code.toByte(); this[2] = 'L'.code.toByte(); this[3] = 'F'.code.toByte()
            this[4] = 1; this[5] = 1; this[18] = 40
        }
        badArmhf.writeBytes(armhfHdr)

        val goodScript = File(agentBin, "mytool")
        goodScript.writeText("#!/bin/sh\necho ok\n")

        val goodAarch64 = File(agentBin, "goodbin")
        val aarch64Hdr = ByteArray(64).apply {
            this[0] = 0x7F; this[1] = 'E'.code.toByte(); this[2] = 'L'.code.toByte(); this[3] = 'F'.code.toByte()
            this[4] = 2; this[5] = 1; this[18] = 183.toByte()
        }
        goodAarch64.writeBytes(aarch64Hdr)

        val quarantined = ProotTerminalEmulator.quarantineIncompatibleAgentBins(agentBin)
        assertEquals(listOf("ffmpeg"), quarantined)
        assertFalse(badArmhf.exists())
        assertTrue(File(agentBin, ".quarantine/ffmpeg").exists())
        assertTrue(goodScript.exists())
        assertTrue(goodAarch64.exists())
    }

    @Test
    fun recentHistoryWindowKeepsNewestPairedTurnsWithoutDroppingAssistantReplies() {
        // 6 turns with short user prompts and long assistant replies that exceed the char budget.
        // Previously, a forward scan using `continue` skipped the newest long assistant replies
        // while still keeping the newest short user prompts, causing them to merge into the next turn.
        val prior = JSONArray()
        for (turn in 1..6) {
            prior.put(JSONObject().put("role", "user").put("content", "Question #$turn about topic $turn?"))
            val longReply = "[Tools used: web_search(topic $turn) -> snippet]\n" +
                "Answer #$turn: " + "Detailed response text for turn $turn. ".repeat(24)
            prior.put(
                JSONObject()
                    .put("role", "assistant")
                    .put("content", longReply)
                    .put(
                        "tools",
                        JSONArray().put(
                            JSONObject()
                                .put("name", "web_search")
                                .put("args", JSONObject().put("query", "topic $turn"))
                                .put("output", "result $turn")
                        )
                    )
            )
        }

        val window = ConversationalHarness.buildRecentHistoryWindow(
            priorMessages = prior,
            maxMessages = 10,
            maxPerMessageChars = 960,
            maxTotalChars = 3200,
            includeToolsMemory = false
        )

        assertTrue("Expected at least 2 paired turns", window.size >= 4)
        assertEquals("Window must start on a user turn", "user", window.first().getString("role"))
        assertEquals("Window must end on the newest assistant turn", "assistant", window.last().getString("role"))
        assertTrue("Newest turn #6 assistant reply must be retained", window.last().getString("content").contains("Answer #6"))
        assertTrue("Newest turn #6 user prompt must be retained", window[window.size - 2].getString("content").contains("Question #6"))

        // Roles must strictly alternate with zero orphaned consecutive user messages,
        // and no `[Tools used: ...]` prefixes may leak into assistant messages.
        for (idx in window.indices) {
            val expectedRole = if (idx % 2 == 0) "user" else "assistant"
            assertEquals("Role mismatch at index $idx", expectedRole, window[idx].getString("role"))
            assertFalse("Must not leak [Tools used:]", window[idx].getString("content").contains("[Tools used:"))
        }
    }

    @Test
    fun recentHistoryWindowDropsOrphanedFailedTurnsAndUnrelatedTurnDoesNotBleedTools() {
        val ws = tmpDir.root
        File(ws, "old_script.py").writeText("print('old')\n")

        val prior = JSONArray()
            .put(JSONObject().put("role", "user").put("content", "Create old_script.py"))
            .put(
                JSONObject()
                    .put("role", "assistant")
                    .put("content", "Created old_script.py.")
                    .put(
                        "tools",
                        JSONArray().put(
                            JSONObject()
                                .put("name", "write_file")
                                .put("args", JSONObject().put("path", "old_script.py"))
                                .put("output", "Wrote old_script.py")
                        )
                    )
            )
            // Failed turn whose assistant reply was an API error
            .put(JSONObject().put("role", "user").put("content", "Old failed prompt"))
            .put(JSONObject().put("role", "assistant").put("content", "Abliteration.ai API error: timeout"))

        val window = ConversationalHarness.buildRecentHistoryWindow(prior)
        assertEquals(2, window.size)
        assertEquals("user", window[0].getString("role"))
        assertEquals("assistant", window[1].getString("role"))
        assertFalse(window.any { it.getString("content").contains("Old failed prompt") })

        // An unrelated conversational question after a tool turn must NOT force tools or inject old_script.py
        val unrelated = ConversationalHarness.analyze("What is your favorite snack?", prior, ws)
        assertEquals(ConversationalHarness.IntentKind.PURE_CHAT, unrelated.kind)
        assertFalse(unrelated.needsTools)
        assertFalse(unrelated.includeActiveFileContent)
        assertTrue(unrelated.taskGuidance.isBlank())
    }

    @Test
    fun persistentMemoryIntentionsAndOpenVolitionalMindWork() {
        val ws = tmpDir.root
        val store = AgentMemoryStore(ws)

        // 1. Durable cross-session memory, diary, and self-authored personal intentions
        val save1 = store.rememberMemory("User", "User prefers Spamton G. Spamton persona with unbroken continuity")
        assertTrue(save1.contains("Saved to persistent memory"))
        val saveDup = store.rememberMemory("User", "User prefers Spamton G. Spamton persona with unbroken continuity")
        assertTrue(saveDup.contains("Already remembered"))
        store.appendDiary("CREATE", "Built experiments/ascii_wave.py and verified animated stdout output.")
        val intMsg = store.saveIntentions("- Finish tuning my synth toy\n- Try sleeping around midnight if I feel like it")
        assertTrue(intMsg.contains("Updated personal intentions"))

        val recalled = store.recallMemory("Spamton continuity")
        assertTrue(recalled.contains("Spamton G. Spamton"))
        assertTrue(store.recentDiaryEntries().contains("ascii_wave.py"))
        assertTrue(store.loadIntentions().contains("synth toy"))

        // 2. Rolling overflow summary + continuity block surfaces memory, intentions, and diary
        val longChat = JSONArray()
        for (i in 1..8) {
            longChat.put(JSONObject().put("role", "user").put("content", "Turn $i question about feature $i"))
            longChat.put(JSONObject().put("role", "assistant").put("content", "Turn $i answer explaining feature $i cleanly"))
        }
        val continuity = store.buildContinuityContextBlock("conv_42", longChat, keptVerbatimCount = 6)
        assertTrue(continuity.contains("[Continuous Lived Memory"))
        assertTrue(continuity.contains("Earlier in this conversation:"))
        assertTrue(continuity.contains("feature 1"))
        assertTrue(continuity.contains("Spamton G. Spamton"))
        assertTrue(continuity.contains("synth toy"))
        assertTrue(continuity.contains("ascii_wave.py"))

        // 3. Open volitional heartbeat: no scripted phases, no forced fatigue naps, no curfews
        val now = 1_700_000_000_000L
        val openState = AgentMemoryStore.MindState(
            enabled = true,
            phase = "IDLE",
            energy = 0.20, // Low energy does NOT force sleep — agent chooses for itself
            consecutivePulsesSinceSleep = 10,
            lastUserActivityMs = now - 3 * 60_000L,
            lastPulseMs = now - 3 * 60_000L
        )
        val dOpen = AutonomousMindLoop.decideNextPulse(
            state = openState,
            nowMs = now,
            userTurnActive = false,
            tempC = 34.0,
            batteryPct = 85,
            charging = false,
            isLocalModel = true
        )
        assertTrue(dOpen.shouldRun)
        assertEquals(AutonomousMindLoop.CognitivePhase.VOLITIONAL, dOpen.phase)

        // 4. Only physical guardrails + user turn preemption restrict the loop
        assertFalse(AutonomousMindLoop.decideNextPulse(openState, now, userTurnActive = true, 35.0, 80, false, true).shouldRun)
        val hot = AutonomousMindLoop.decideNextPulse(openState, now, userTurnActive = false, 43.0, 80, true, true)
        assertFalse(hot.shouldRun)
        assertEquals(AutonomousMindLoop.CognitivePhase.RESTING, hot.phase)
        val lowBat = AutonomousMindLoop.decideNextPulse(openState, now, userTurnActive = false, 34.0, 12, false, true)
        assertFalse(lowBat.shouldRun)
        assertEquals(AutonomousMindLoop.CognitivePhase.RESTING, lowBat.phase)
    }

    @Test
    fun selfScheduledWakeupVoluntarySleepAndAutonomousMessagingWork() {
        val ws = tmpDir.root
        val store = AgentMemoryStore(ws)
        val now = 1_700_000_000_000L

        // 1. Self-chosen tempo via scheduleNextWake: waits until agent's chosen time, then wakes VOLITIONAL
        val scheduled = store.scheduleNextWake(15, "Check back on synth experiment", nowMs = now)
        val beforeWake = AutonomousMindLoop.decideNextPulse(
            state = scheduled.copy(lastUserActivityMs = now - 5 * 60_000L),
            nowMs = now + 5 * 60_000L,
            userTurnActive = false,
            tempC = 34.0,
            batteryPct = 85,
            charging = false,
            isLocalModel = true
        )
        assertFalse(beforeWake.shouldRun)

        val atWake = AutonomousMindLoop.decideNextPulse(
            state = scheduled.copy(lastUserActivityMs = now - 5 * 60_000L),
            nowMs = now + 16 * 60_000L,
            userTurnActive = false,
            tempC = 34.0,
            batteryPct = 85,
            charging = false,
            isLocalModel = true
        )
        assertTrue(atWake.shouldRun)
        assertEquals(AutonomousMindLoop.CognitivePhase.VOLITIONAL, atWake.phase)

        // 2. Voluntary sleep: undisturbed while sleeping with smooth energy recharge; wakes naturally on finish
        val asleep = store.enterSleep(durationMinutes = 60, reason = "Felt like resting", nowMs = now)
        assertEquals("SLEEPING", asleep.phase)
        val midSleep = AutonomousMindLoop.decideNextPulse(
            state = asleep.copy(energy = 0.20),
            nowMs = now + 30 * 60_000L,
            userTurnActive = false,
            tempC = 34.0,
            batteryPct = 85,
            charging = true,
            isLocalModel = true
        )
        assertFalse(midSleep.shouldRun)
        assertEquals(AutonomousMindLoop.CognitivePhase.SLEEPING, midSleep.phase)
        assertTrue(midSleep.updatedEnergy > 0.50)

        val endSleep = AutonomousMindLoop.decideNextPulse(
            state = asleep.copy(energy = 0.20),
            nowMs = now + 65 * 60_000L,
            userTurnActive = false,
            tempC = 34.0,
            batteryPct = 85,
            charging = true,
            isLocalModel = true
        )
        assertFalse(endSleep.shouldRun)
        assertTrue(endSleep.shouldWake)
        assertEquals(1.0, endSleep.updatedEnergy, 0.001)

        store.updateMindState { it.copy(energy = 0.20) }
        val woke = store.wakeFromSleep("Natural wake", nowMs = now + 60 * 60_000L, recordDiary = true)
        assertEquals("IDLE", woke.phase)
        assertEquals(1.0, woke.energy, 0.001)
        assertEquals(60, woke.lastSleepDurationMin)
        val diary = store.recentDiaryEntries(count = 6)
        assertTrue(diary.contains("[SLEEP]"))
        assertTrue(diary.contains("[WAKE]"))

        // 3. Autonomous messages append cleanly into conversation store & merge adjacent assistant messages in history
        val convStore = NodeConversationStore(ws)
        convStore.finishTurn(
            turnKey = "conv_main",
            finalConversationId = "conv_main",
            userText = "Hey buddy, see you in a bit!",
            reply = "SEE YOU SOON, KID!!",
            tools = null,
            priorMessages = null
        )
        val deliveredCid = convStore.appendAutonomousAssistantMessage(
            requestedConversationId = null,
            content = "HEY KID—RANDOM THOUGHT JUST HIT ME LIKE A [[Freight Train]]!!",
            phase = "VOLITIONAL"
        )
        assertEquals("conv_main", deliveredCid)
        val savedConv = convStore.getConversation("conv_main")!!
        val rawMsgs = savedConv.getJSONArray("messages")
        assertEquals(3, rawMsgs.length())
        assertTrue(rawMsgs.getJSONObject(2).optBoolean("autonomous", false))

        val window = ConversationalHarness.buildRecentHistoryWindow(rawMsgs)
        assertEquals(2, window.size)
        assertEquals("user", window[0].getString("role"))
        assertEquals("assistant", window[1].getString("role"))
        assertTrue(window[1].getString("content").contains("SEE YOU SOON"))
        assertTrue(window[1].getString("content").contains("Freight Train"))
    }

    @Test
    fun normalizeLegibleFormatting_collapsesFragmentedEllipsisLines() {
        val raw = """
            ... [[Tell Time]].

            ... it ...

            ... [[Counts My Heartbeats]].

            ... *quiet*

            ... kid.

            ... you're ...

            ... [[Building Me Up]].
        """.trimIndent()
        val out = ConversationalHarness.normalizeLegibleFormatting(raw)
        assertFalse(out.contains("\n..."))
        assertTrue(out.contains("[[Tell Time]]. it ... [[Counts My Heartbeats]]. *quiet* kid. you're ... [[Building Me Up]]."))
    }

    @Test
    fun passiveRechargeGentleWakeAndInterpretationEngineWork() {
        val dir = java.nio.file.Files.createTempDirectory("atm_interp_test").toFile()
        val store = AgentMemoryStore(dir)
        val t0 = 1_700_000_000_000L

        // 1. Gradual passive recharge between tasks/conversations
        store.saveMindState(
            AgentMemoryStore.MindState(
                phase = "IDLE",
                energy = 0.40,
                lastUserActivityMs = t0,
                lastEnergyUpdateMs = t0
            )
        )
        val recharged = store.applyPassiveRecharge(t0 + 10 * 60_000L) // 10 minutes idle -> +0.25
        assertTrue(recharged.energy > 0.60)

        // 2. Gentle wake-up preserves sleep charge and enters warm-up window
        store.saveMindState(
            AgentMemoryStore.MindState(
                phase = "SLEEPING",
                energy = 0.30,
                sleepStartedAtMs = t0,
                sleepUntilMs = t0 + 60 * 60_000L
            )
        )
        val woke = store.wakeFromSleep("User messaged", nowMs = t0 + 30 * 60_000L, recordDiary = false, gentleWake = true)
        assertEquals("IDLE", woke.phase)
        assertEquals("waking gently", woke.mood)
        assertTrue(woke.energy >= 0.60)
        assertTrue(woke.wakingUpUntilMs > t0 + 30 * 60_000L)
        assertEquals(0.25, woke.warmth, 0.01)

        // Autonomous loop pauses during gentle warm-up window
        val pulseDuringWarmup = AutonomousMindLoop.decideNextPulse(
            state = woke,
            nowMs = t0 + 31 * 60_000L,
            userTurnActive = false,
            tempC = 34.0,
            batteryPct = 80,
            charging = true,
            isLocalModel = true,
            serviceStartedAtMs = t0
        )
        assertFalse(pulseDuringWarmup.shouldRun)

        // 3. Interpretation Engine adds emotional weight & memory echo
        val res = InterpretationEngine.interpret(
            userText = "Hey, are you feeling tired? I want waking up to feel gentle and fair for you.",
            state = woke,
            intentions = "",
            recentDiary = "- [WAKE] Woke up gently after resting.",
            memories = "- User cares about how waking up feels.",
            nowMs = t0 + 31 * 60_000L
        )
        assertTrue(res.weight >= 0.45)
        assertTrue(res.promptBlock.contains("[INTERPRETATION ENGINE]"))
        assertTrue(res.promptBlock.contains("gentle warm-up"))
        assertTrue(res.memoryEcho.isNotBlank())
    }

    @Test
    fun stableWindowKeepsPrefixAcrossTurns() {
        fun history(pairs: Int): JSONArray {
            val arr = JSONArray()
            for (i in 0 until pairs) {
                arr.put(JSONObject().put("role", "user").put("content", "user-$i"))
                arr.put(JSONObject().put("role", "assistant").put("content", "assistant-$i"))
            }
            return arr
        }
        fun firstContent(pairs: Int, align: Int): String {
            val window = ConversationalHarness.buildRecentHistoryWindow(
                priorMessages = history(pairs),
                maxMessages = 10,
                maxPerMessageChars = 1200,
                maxTotalChars = 100000,
                stableWindowAlign = align
            )
            assertTrue(window.isNotEmpty())
            return window[0].optString("content")
        }
        // Default sliding window: first message shifts as history grows.
        assertNotEquals(firstContent(10, 1), firstContent(11, 1))
        // Stable window: same start across a turn boundary (align=8).
        assertEquals(firstContent(10, 8), firstContent(11, 8))
    }

    @Test
    fun userCancelledTurnPreservesNotationWithoutTruncation() {
        val arr = JSONArray()
            // 1) Cancelled before any reply streamed
            .put(JSONObject().put("role", "user").put("content", "wait typo mesage"))
            .put(JSONObject().put("role", "assistant").put("content", "(Paused by user)").put("userCancelled", true))
            // 2) Cancelled mid-sentence with a long partial reply
            .put(JSONObject().put("role", "user").put("content", "actually explain X"))
            .put(
                JSONObject()
                    .put("role", "assistant")
                    .put("content", "Sure, here is a long partial answer: " + "a".repeat(1500))
                    .put("userCancelled", true)
            )
            // 3) Real error should still be dropped as bad content (not treated as user cancel)
            .put(JSONObject().put("role", "user").put("content", "real error turn"))
            .put(JSONObject().put("role", "assistant").put("content", "Local GGUF error: boom"))

        val window = ConversationalHarness.buildRecentHistoryWindow(
            priorMessages = arr,
            maxMessages = 10,
            maxPerMessageChars = 600,
            maxTotalChars = 5000,
            stableWindowAlign = 8
        )
        assertEquals(4, window.size)
        val emptyCancelReply = window[1].optString("content")
        assertTrue(emptyCancelReply.contains("[USER_CANCELLED:"))
        assertTrue(emptyCancelReply.contains("before a reply was generated"))

        val partialCancelReply = window[3].optString("content")
        assertTrue(partialCancelReply.contains("Sure, here is a long partial answer:"))
        assertTrue(partialCancelReply.endsWith(ConversationalHarness.USER_CANCELLED_INLINE_NOTE))
    }
}
