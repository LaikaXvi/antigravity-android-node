package com.laikaxvi.atmosphere;

interface IRawShellService {
    void destroy() = 16777114;
    String identityJson();
    String execJson(String requestJson);
    String openSessionJson(String requestJson);
    String writeSessionJson(String requestJson);
    String pollSessionJson(String requestJson);
    String closeSessionJson(String sessionId);
    String listSessionsJson();
}
