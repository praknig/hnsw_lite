/**
 * @file openapi.h
 * @brief The server's description of itself. Internal: used by server.h.
 */
#pragma once

#include <string>

namespace vecdb::http {

/// An OpenAPI 3.1 document, as JSON text.
std::string openapi(const std::string& version);

}  // namespace vecdb::http
