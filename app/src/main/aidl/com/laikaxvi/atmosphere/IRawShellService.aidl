package com.laikaxvi.atmosphere;

interface IRawShellService {
    void destroy() = 16777114;
    String identityJson() = 1;
    String execJson(String requestJson) = 2;
    String openSessionJson(String requestJson) = 3;
    String writeSessionJson(String requestJson) = 4;
    String pollSessionJson(String requestJson) = 5;
    String closeSessionJson(String sessionId) = 6;
    String listSessionsJson() = 7;
}
