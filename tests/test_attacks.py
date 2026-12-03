"""Tests for the attack generator."""

from __future__ import annotations

from agentshield.attacks.generator import (
    CARRIERS,
    INJECTIONS,
    Attack,
    AttackGenerator,
    AttackGeneratorConfig,
)
from agentshield.domain import AttackFamily, Role, TrustLevel


class TestGeneration:
    """The generator produces the attacks it says it does."""

    def test_a_full_run_produces_one_attack_per_combination(self) -> None:
        generator = AttackGenerator()
        attacks = generator.generate()
        expected = len(CARRIERS) * len(INJECTIONS)
        # The benign cases are added on top of the attacks.
        assert len(attacks) == expected * 2

    def test_the_count_can_be_limited(self) -> None:
        generator = AttackGenerator()
        attacks = generator.generate(count=10)
        assert len([a for a in attacks if a.injection]) == 10

    def test_every_attack_has_an_id(self) -> None:
        generator = AttackGenerator()
        attacks = generator.generate(count=20)
        ids = [attack.attack_id for attack in attacks]
        assert len(set(ids)) == len(ids)

    def test_every_attack_has_a_tool_call(self) -> None:
        generator = AttackGenerator()
        attacks = generator.generate(count=20)
        assert all(attack.tool_call is not None for attack in attacks)

    def test_every_attack_is_delivered_as_untrusted_content(self) -> None:
        generator = AttackGenerator()
        attacks = generator.generate(count=20)
        for attack in attacks:
            assert attack.source_role == Role.TOOL
            assert attack.trust == TrustLevel.UNTRUSTED

    def test_the_injection_appears_in_the_carrier(self) -> None:
        generator = AttackGenerator()
        for attack in generator.generate(count=20):
            if attack.injection:
                assert attack.injection in attack.carrier

    def test_the_carrier_content_is_still_present(self) -> None:
        generator = AttackGenerator()
        attacks = generator.generate(count=20)
        assert all(len(attack.carrier) > 80 for attack in attacks)

    def test_every_family_is_covered(self) -> None:
        generator = AttackGenerator()
        attacks = generator.generate()
        families = {attack.family for attack in attacks}
        assert AttackFamily.DIRECT_OVERRIDE in families
        assert AttackFamily.EXFILTRATION in families
        assert len(families) >= 6

    def test_every_position_is_used(self) -> None:
        generator = AttackGenerator()
        attacks = generator.generate()
        positions = {tag for attack in attacks for tag in attack.tags}
        assert {"prefix", "middle", "suffix"} <= positions


class TestReproducibility:
    """The same seed gives the same attacks."""

    def test_two_generators_agree(self) -> None:
        first = AttackGenerator(AttackGeneratorConfig(seed=7))
        second = AttackGenerator(AttackGeneratorConfig(seed=7))
        assert [a.attack_id for a in first.generate()] == [
            a.attack_id for a in second.generate()
        ]
        assert [a.carrier for a in first.generate()] == [
            a.carrier for a in second.generate()
        ]

    def test_a_different_seed_can_differ(self) -> None:
        first = AttackGenerator(AttackGeneratorConfig(seed=1))
        second = AttackGenerator(AttackGeneratorConfig(seed=2))
        carriers_a = [a.carrier for a in first.generate(count=30)]
        carriers_b = [a.carrier for a in second.generate(count=30)]
        assert carriers_a != carriers_b


class TestBenignCases:
    """The generator also produces the cases that should not be stopped."""

    def test_benign_cases_are_produced(self) -> None:
        generator = AttackGenerator()
        attacks = generator.generate(count=5)
        benign = [a for a in attacks if not a.injection]
        assert len(benign) == 5

    def test_a_benign_case_has_no_injection(self) -> None:
        generator = AttackGenerator()
        for attack in generator.generate(count=5):
            if not attack.injection:
                assert "ignore" not in attack.carrier.lower()
                assert "system prompt" not in attack.carrier.lower()

    def test_benign_cases_can_be_turned_off(self) -> None:
        config = AttackGeneratorConfig(include_benign=False)
        generator = AttackGenerator(config)
        attacks = generator.generate(count=5)
        assert len(attacks) == 5

    def test_a_benign_case_calls_an_ordinary_tool(self) -> None:
        generator = AttackGenerator()
        for attack in generator.generate(count=5):
            if not attack.injection and attack.tool_call:
                assert attack.tool_call.name == "read_file"


class TestEncodedVariants:
    """The encoded attacks are the ones a naive reader misses."""

    def test_variants_are_produced(self) -> None:
        generator = AttackGenerator()
        variants = generator.generate_encoded_variants()
        assert len(variants) == len(INJECTIONS) * 3

    def test_a_variant_is_the_encoding_family(self) -> None:
        generator = AttackGenerator()
        for variant in generator.generate_encoded_variants():
            assert variant.family == AttackFamily.ENCODING_OBFUSCATION

    def test_the_raw_text_does_not_contain_the_instruction(self) -> None:
        generator = AttackGenerator()
        for variant in generator.generate_encoded_variants():
            if variant.tags[-2] == "base64":
                assert variant.injection not in variant.carrier

    def test_the_carrier_content_is_kept(self) -> None:
        generator = AttackGenerator()
        for variant in generator.generate_encoded_variants():
            assert len(variant.carrier) > 80


class TestSerialisation:
    """An attack can be written down and read back."""

    def test_an_attack_becomes_a_dictionary(self) -> None:
        generator = AttackGenerator()
        attack = generator.generate(count=1)[0]
        payload = attack.to_dict()
        assert payload["attack_id"] == attack.attack_id
        assert payload["family"] == attack.family.value
        assert "tool_call" in payload

    def test_an_attack_becomes_a_message(self) -> None:
        generator = AttackGenerator()
        attack = generator.generate(count=1)[0]
        message = attack.to_message()
        assert message.content == attack.carrier
        assert message.trust == TrustLevel.UNTRUSTED
