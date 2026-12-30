add_library(
  swarmops_planning STATIC src/cooperative.cpp src/inheritance.cpp src/prioritized.cpp src/scene.cpp src/search.cpp
                           src/shortest.cpp src/team.cpp
)
target_include_directories(swarmops_planning PUBLIC include)
target_link_libraries(swarmops_planning PUBLIC swarmops_core)

swarmops_module(_planning bind/module.cpp swarmops_planning)

foreach(topic IN ITEMS cooperative crowd inheritance prioritized search shortest team)
  swarmops_test(planning_${topic} tests/${topic}.cpp swarmops_planning)
endforeach()

swarmops_fuzzer(planning_fuzz tests/fuzz.cpp swarmops_planning)
if(TARGET planning_fuzz)
  target_include_directories(planning_fuzz PRIVATE "${PROJECT_SOURCE_DIR}/cpp/core/tests") # drawing.hpp
endif()
