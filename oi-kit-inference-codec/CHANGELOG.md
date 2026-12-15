# Changelog

## 0.6.0

Codec bindings and partition plans use runtime 0.6. Update the runtime dependency when supplying component definitions or implementing `ParameterUnitMechanisms`.

## 0.5.0

Codec construction and execution expose runtime 0.5 and neural 0.3 types. Use matching versions for partition plans and backend implementations.

## 0.4.0

Codec preparation and execution APIs use runtime 0.4. Consumers passing component definitions, partition types or residency settings should use the same runtime version.

## 0.3.0

Codec construction and execution use the new neural backend and runtime types. Codec failures supply a portable classification.

## 0.2.0

Codec construction and execution APIs use the core and runtime 0.2 contracts. Update downstream backend implementations to the same versions.
