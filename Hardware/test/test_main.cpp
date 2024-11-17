#include <Arduino.h>
#include <unity.h>

void setUp() {}

void tearDown() {}

void test_hello_world() {
    TEST_ASSERT_EQUAL(1 + 1, 2);
}

void setup() {
    UNITY_BEGIN();
    RUN_TEST(test_hello_world);
    UNITY_END();
}

void loop() {}