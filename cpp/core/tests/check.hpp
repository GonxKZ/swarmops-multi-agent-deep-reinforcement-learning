// All that a native test needs: a program that says what failed and returns 1. CTest runs them.
#pragma once
#include <iostream>
#include <source_location>
#include <string_view>

namespace swarmops::test {

inline int failures = 0;

inline void check(bool ok, std::string_view what, std::source_location at = std::source_location::current()) {
  if (ok) return;
  ++failures;
  std::cerr << at.file_name() << ':' << at.line() << ": " << what << '\n';
}

template <class Error, class Body>
void check_throws(Body body, std::string_view what, std::source_location at = std::source_location::current()) {
  try {
    body();
  } catch (const Error&) {
    return;
  }
  check(false, what, at);
}

inline int result() { return failures == 0 ? 0 : 1; }

}  // namespace swarmops::test
