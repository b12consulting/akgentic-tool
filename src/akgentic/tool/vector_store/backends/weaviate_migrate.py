"""Rebuild a Weaviate class in place so that its filter properties match whole values.

    python -m akgentic.tool.vector_store.backends.weaviate_migrate --url <cluster-url> \\
        [--api-key-env VAR] [--collection NAME ...] [--dry-run]

A class created by an older version of :mod:`akgentic.tool.vector_store.backends.weaviate`
declares a filter property without field tokenisation, and Weaviate fixes a property's
tokenisation when the property is created. This command rebuilds such a class under its own
name through the backend's own :func:`~akgentic.tool.vector_store.backends.weaviate.create_class`,
keeping every object id, property and vector, so a migrated class is indistinguishable from one
the backend creates.

**Stop every team on the cluster first.** The command does not detect writers, and a write made
while it runs is lost.

**It never re-embeds.** Every vector is read back from the cluster and written unchanged, and
this module imports nothing that could produce one. An object read back without a vector stops
the command; while the class is being copied out, that is before the class is deleted.

**Per class**, the state of the class ``X`` and of its copy ``X__migrating`` decides the step
(:func:`decide_action`), so a run that stopped part-way resumes when it is run again:

1. copy out: create ``X__migrating``, copy every object of every tenant into it, and verify the
   per-tenant object counts;
2. copy back: delete ``X``, recreate it, copy every object back, and verify again;
3. delete ``X__migrating``.

**A refusal** (a named class that does not exist, a class that is not multi-tenant, a tenant that
is not active, of ``X`` or of the copy a restart reads) is found before anything is written, and
so is an error the cluster returns while the classes are read. **A stop** (a count that does not
match, a rejected write, an object with no vector, a copy holding an object its class does not
hold, an error the cluster returns) ends the run at that class and keeps ``X__migrating`` when
there is one; classes already migrated stay migrated, and later ones are left untouched.
"""

from __future__ import annotations

import argparse
import os
import sys
from enum import StrEnum
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, Field

from akgentic.tool.vector_store.backends.weaviate import (
    MIGRATE_COMMAND,
    _connect_weaviate,
    create_class,
    outdated_filter_properties,
)
from akgentic.tool.vector_store.client import ClusterKey

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import weaviate
    import weaviate.collections
    from weaviate.outputs.config import CollectionConfig

MIGRATING_SUFFIX: Final[str] = "__migrating"
"""Appended to a class's name to name the copy the class is rebuilt from."""

VECTOR_NAME: Final[str] = "default"
"""The named vector ``create_class`` declares; every vector is read and written under it."""


class MigrationError(Exception):
    """A refusal or a stop. The message names the class and the reason."""


class Action(StrEnum):
    """The step the state of a class and of its copy decides (see :func:`decide_action`)."""

    UP_TO_DATE = "up to date, nothing to do"
    MIGRATE = "copy out, recreate, copy back"
    RESTART = "delete the partial copy, then copy out, recreate, copy back"
    RESUME = "recreate, copy back"
    COPY_BACK = "copy back"


class ClassState(BaseModel):
    """What the cluster holds for one class ``X``, read before any write.

    Attributes:
        name: The class, as Weaviate stores its name.
        exists: Whether ``X`` exists.
        outdated: Whether ``X`` exists and :func:`outdated_filter_properties` reports on it.
        copy_exists: Whether ``X__migrating`` exists.
    """

    name: str
    exists: bool
    outdated: bool
    copy_exists: bool


class TenantReport(BaseModel):
    """One tenant of the class a copy reads.

    Attributes:
        name: The tenant.
        status: Its activity status, as Weaviate reports it.
        active: Whether the status is ``ACTIVE``; the copy refuses any other.
        count: Its object count, when counted; never for a tenant that is not active.
    """

    name: str
    status: str
    active: bool
    count: int | None = None


class ClassPlan(BaseModel):
    """What the command does to one class, decided before any write.

    Attributes:
        name: The class ``X``.
        action: The step its state decides.
        source: The class the copy reads (``X``, or ``X__migrating`` when resuming); ``None``
            when nothing is copied.
        tenants: Every tenant of *source*.
        copy_tenants: Every tenant of ``X__migrating`` when a restart reads its ids before
            dropping it; empty for every other action.
    """

    name: str
    action: Action
    source: str | None = None
    tenants: list[TenantReport] = Field(default_factory=list)
    copy_tenants: list[TenantReport] = Field(default_factory=list)

    @property
    def refusals(self) -> list[str]:
        """One line per tenant the run reads that is not active; empty when the run may go on."""
        read = ((self.source, self.tenants), (copy_name(self.name), self.copy_tenants))
        return [
            f"Class '{name}': tenant '{tenant.name}' is {tenant.status}. "
            "Activate it and run the command again."
            for name, tenants in read
            for tenant in tenants
            if not tenant.active
        ]


def copy_name(name: str) -> str:
    """The name of the copy class *name* is rebuilt from."""
    return f"{name}{MIGRATING_SUFFIX}"


def normalise_class_name(name: str) -> str:
    """*name* as Weaviate stores it: the first letter upper-cased."""
    return name[:1].upper() + name[1:]


def decide_action(state: ClassState) -> Action:
    """The step the state of ``X`` and ``X__migrating`` decides.

    - ``X`` up to date, no copy: :attr:`Action.UP_TO_DATE`, and nothing is written.
    - ``X`` outdated, no copy: :attr:`Action.MIGRATE`.
    - ``X`` outdated, a copy: :attr:`Action.RESTART`; the copy may be partial, so it is
      dropped first.
    - no ``X``, a copy: :attr:`Action.RESUME`; recreate ``X`` and copy back.
    - ``X`` up to date, a copy: :attr:`Action.COPY_BACK`, an upsert by object id; ``X`` is
      never deleted.
    - neither: refused.

    Args:
        state: The observed state.

    Returns:
        The action.

    Raises:
        MigrationError: When neither class exists.
    """
    if not state.exists:
        if not state.copy_exists:
            msg = (
                f"Class '{state.name}' does not exist, and neither does '{copy_name(state.name)}'."
            )
            raise MigrationError(msg)
        return Action.RESUME
    if state.outdated:
        return Action.RESTART if state.copy_exists else Action.MIGRATE
    return Action.COPY_BACK if state.copy_exists else Action.UP_TO_DATE


def select_classes(
    configs: Mapping[str, CollectionConfig], names: Sequence[str] | None
) -> list[str]:
    """The classes a run migrates, as Weaviate stores their names.

    Named classes are normalised (:func:`normalise_class_name`) and kept in the order given,
    once each. With no name, every class :func:`outdated_filter_properties` reports on (the
    rule the backend's bind warning uses), plus every ``X`` that has an ``X__migrating``,
    whether or not ``X`` exists. A ``__migrating`` class is never itself selected.

    Args:
        configs: Every class on the cluster, by stored name.
        names: The classes the operator named, or ``None``.

    Returns:
        The selected class names.

    Raises:
        MigrationError: When a named class is itself a ``__migrating`` copy.
    """
    if names:
        selected = list(dict.fromkeys(normalise_class_name(name) for name in names))
        for name in selected:
            if name.endswith(MIGRATING_SUFFIX):
                original = name.removesuffix(MIGRATING_SUFFIX)
                msg = f"Class '{name}' is the copy of '{original}'. Name '{original}' instead."
                raise MigrationError(msg)
        return selected
    return sorted(
        {
            name.removesuffix(MIGRATING_SUFFIX)
            for name, config in configs.items()
            if name.endswith(MIGRATING_SUFFIX) or outdated_filter_properties(config)
        }
    )


def _flat_vector(vectors: Mapping[str, list[float] | list[list[float]]]) -> list[float] | None:
    """The object's ``default`` vector as a flat list of floats, or ``None`` when it has none.

    A missing vector reads back as ``{}``; a multi-vector as a list of lists. Neither can be
    copied as the single vector ``create_class`` declares, and nothing is ever re-embedded.
    """
    vector = vectors.get(VECTOR_NAME)
    if not vector:
        return None
    flat = [value for value in vector if isinstance(value, float)]
    return flat if len(flat) == len(vector) else None


def _count(handle: weaviate.collections.Collection) -> int:
    """The number of objects a tenanted *handle* holds."""
    total = handle.aggregate.over_all(total_count=True).total_count
    return 0 if total is None else total


def _ids(handle: weaviate.collections.Collection) -> set[str]:
    """The id of every object a tenanted *handle* holds, reading no property and no vector."""
    return {str(obj.uuid) for obj in handle.iterator(return_properties=[])}


def _say(line: str) -> None:
    """Report progress on stdout."""
    print(line, flush=True)


def _complain(line: str) -> None:
    """Report a refusal or a stop on stderr."""
    print(line, file=sys.stderr, flush=True)


class _Migration:
    """One run against one client.

    Holds the class handles it fetched: every ``collections.get`` builds a ``Collection``
    whose batch thread pool is never shut down, so each class handle is fetched once, and
    each tenant handle once per tenant per step. Also holds the classes that exist, read
    when planning and kept current by each create and delete, so a stop names a copy as
    kept only when there is one.
    """

    def __init__(self, client: weaviate.WeaviateClient) -> None:
        self._client = client
        self._handles: dict[str, weaviate.collections.Collection] = {}
        self._existing: set[str] = set()

    def holds(self, name: str) -> bool:
        """Whether class *name* exists, as this run last read or left it."""
        return name in self._existing

    def _handle(self, name: str) -> weaviate.collections.Collection:
        """The base handle of class *name*, fetched once."""
        handle = self._handles.get(name)
        if handle is None:
            handle = self._client.collections.get(name)
            self._handles[name] = handle
        return handle

    # ------------------------------------------------------------------
    # Planning: reads only
    # ------------------------------------------------------------------

    def plan(self, names: Sequence[str] | None, *, count: bool) -> list[ClassPlan]:
        """Plan every selected class, refusing a missing or plain one before any write.

        Args:
            names: The classes the operator named, or ``None`` for every class that needs it.
            count: Whether to count each active tenant's objects (the dry run reports them).

        Returns:
            One plan per selected class, in selection order.

        Raises:
            MigrationError: On a named class that exists under neither name, a class that
                is not multi-tenant, or an error the cluster returns while the classes are
                read; the message names the class being planned. Nothing is written then.
        """
        from weaviate.exceptions import WeaviateBaseError

        try:
            configs = self._client.collections.list_all(simple=False)
        except WeaviateBaseError as error:
            msg = f"Stopped while reading the classes on the cluster: {error}. Nothing was written."
            raise MigrationError(msg) from error
        self._existing = set(configs)
        plans: list[ClassPlan] = []
        for name in select_classes(configs, names):
            try:
                plans.append(self._plan_class(name, configs, count=count))
            except WeaviateBaseError as error:
                msg = f"Stopped at class '{name}' while planning: {error}. Nothing was written."
                raise MigrationError(msg) from error
        return plans

    def _plan_class(
        self, name: str, configs: Mapping[str, CollectionConfig], *, count: bool
    ) -> ClassPlan:
        """Plan one class from the configs read once for the whole run."""
        copy = copy_name(name)
        for existing in (name, copy):
            config = configs.get(existing)
            if config is not None and not config.multi_tenancy_config.enabled:
                msg = (
                    f"Class '{existing}' is plain (not multi-tenant), and this command rebuilds "
                    "only multi-tenant classes."
                )
                raise MigrationError(msg)
        source_config = configs.get(name)
        state = ClassState(
            name=name,
            exists=source_config is not None,
            outdated=source_config is not None and bool(outdated_filter_properties(source_config)),
            copy_exists=copy in configs,
        )
        action = decide_action(state)
        if action is Action.UP_TO_DATE:
            return ClassPlan(name=name, action=action)
        source = name if action in (Action.MIGRATE, Action.RESTART) else copy
        tenants = self._tenant_reports(source, count=count)
        restart = action is Action.RESTART
        copy_tenants = self._tenant_reports(copy, count=False) if restart else []
        return ClassPlan(
            name=name, action=action, source=source, tenants=tenants, copy_tenants=copy_tenants
        )

    def _tenant_reports(self, source: str, *, count: bool) -> list[TenantReport]:
        """Every tenant of *source* with its status, and its count when asked and active."""
        from weaviate.classes.tenants import TenantActivityStatus

        handle = self._handle(source)
        reports: list[TenantReport] = []
        for tenant, info in sorted(handle.tenants.get().items()):
            active = info.activity_status == TenantActivityStatus.ACTIVE
            total = _count(handle.with_tenant(tenant)) if count and active else None
            status = info.activity_status.value
            reports.append(TenantReport(name=tenant, status=status, active=active, count=total))
        return reports

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def execute(self, plan: ClassPlan) -> None:
        """Take the steps *plan* decided, in order.

        Raises:
            MigrationError: On a count mismatch, a rejected write, an object with no
                vector, or a copy beside an outdated ``X`` holding an object ``X`` does not
                hold. Nothing after the failing step runs, so ``X__migrating`` is kept and,
                while copying out, ``X`` is not deleted.
        """
        name, copy = plan.name, copy_name(plan.name)
        _say(f"{name}: {plan.action.value}")
        if plan.action is Action.UP_TO_DATE:
            return
        if plan.action is Action.RESTART:
            self._check_partial(name)
            self._delete(copy)
        if plan.action in (Action.MIGRATE, Action.RESTART):
            self._create(copy)
            self._copy(name, copy)
            self._delete(name)
        if plan.action is not Action.COPY_BACK:
            self._create(name)
        self._copy(copy, name)
        self._delete(copy)
        _say(f"{name}: migrated")

    def _check_partial(self, name: str) -> None:
        """Keep ``X__migrating`` unless, tenant by tenant, every object it holds is one ``X`` holds.

        A copy beside a class that still needs migrating is a copy-out that stopped part-way:
        every object in it was copied from ``X`` under its own id, so its ids are a subset of
        ``X``'s, and it is dropped. A copy holding an id ``X`` does not hold is not that copy,
        and may be the only place that object is: the run stops and keeps both classes. A
        count says nothing here: a copy holding other objects may hold as many as ``X`` or
        fewer. Only ids are read.

        Raises:
            MigrationError: When a tenant of the copy holds an object id that the same tenant
                of ``X`` does not hold.
        """
        copy = copy_name(name)
        source, partial = self._handle(name), self._handle(copy)
        held = source.tenants.get()
        for tenant in sorted(partial.tenants.get()):
            expected = _ids(source.with_tenant(tenant)) if tenant in held else set()
            extra = _ids(partial.with_tenant(tenant)) - expected
            if extra:
                msg = (
                    f"Class '{copy}', tenant '{tenant}' holds {len(extra)} object(s) that "
                    f"'{name}' does not hold, so it is not a partial copy of '{name}'. "
                    "Nothing was deleted, and both classes are kept."
                )
                raise MigrationError(msg)

    def _create(self, name: str) -> None:
        create_class(self._client, name)
        self._existing.add(name)
        _say(f"{name}: created")

    def _delete(self, name: str) -> None:
        self._client.collections.delete(name)
        self._existing.discard(name)
        self._handles.pop(name, None)
        _say(f"{name}: deleted")

    def _copy(self, source: str, target: str) -> None:
        """Copy every tenant of *source* into *target*, creating the tenants it lacks.

        Raises:
            MigrationError: As :meth:`_copy_tenant`, or when the two classes do not end
                with the same tenants.
        """
        from weaviate.classes.tenants import Tenant

        read, write = self._handle(source), self._handle(target)
        tenants = sorted(read.tenants.get())
        present = write.tenants.get()
        missing = [Tenant(name=tenant) for tenant in tenants if tenant not in present]
        if missing:
            write.tenants.create(missing)
        for tenant in tenants:
            self._copy_tenant(read.with_tenant(tenant), write.with_tenant(tenant), tenant)
        written = sorted(write.tenants.get())
        if written != tenants:
            msg = (
                f"Class '{target}' has the tenants {written} after the copy, "
                f"and '{source}' has {tenants}."
            )
            raise MigrationError(msg)

    def _copy_tenant(
        self,
        read: weaviate.collections.Collection,
        write: weaviate.collections.Collection,
        tenant: str,
    ) -> None:
        """Copy one tenant's objects, keeping each id, property and vector, then verify.

        Raises:
            MigrationError: On an object with no single ``default`` vector, a batch that
                reports a rejected object, or object counts that differ afterwards.
        """
        with write.batch.dynamic() as batch:
            for obj in read.iterator(include_vector=True):
                vector = _flat_vector(obj.vector)
                if vector is None:
                    msg = (
                        f"Class '{read.name}', tenant '{tenant}': object {obj.uuid} has no "
                        f"'{VECTOR_NAME}' vector to copy, and nothing is re-embedded."
                    )
                    raise MigrationError(msg)
                properties = {
                    key: value for key, value in obj.properties.items() if value is not None
                }
                batch.add_object(uuid=obj.uuid, properties=properties, vector={VECTOR_NAME: vector})
        failed = write.batch.failed_objects
        if failed:
            msg = (
                f"{len(failed)} object(s) failed to write to class '{write.name}', "
                f"tenant '{tenant}': {failed[0].message}"
            )
            raise MigrationError(msg)
        copied, expected = _count(write), _count(read)
        if copied != expected:
            msg = (
                f"Class '{write.name}', tenant '{tenant}' holds {copied} object(s) after the "
                f"copy, and '{read.name}' holds {expected}."
            )
            raise MigrationError(msg)
        _say(f"{write.name}: tenant '{tenant}': {copied} object(s) copied from {read.name}")


def _report(plan: ClassPlan) -> None:
    """Print what a run would do to the class *plan* covers, and each tenant it would read."""
    reads = f" (reads {plan.source})" if plan.source else ""
    _say(f"{plan.name}: {plan.action.value}{reads}")
    for tenant in plan.tenants:
        count = "count unavailable" if tenant.count is None else f"{tenant.count} object(s)"
        _say(f"  tenant '{tenant.name}': {tenant.status}, {count}")
    for tenant in plan.copy_tenants:
        _say(f"  tenant '{tenant.name}' of {copy_name(plan.name)}: {tenant.status}")


def _execute_all(run: _Migration, plans: list[ClassPlan]) -> int:
    """Execute every plan in order, stopping at the first class that fails.

    A stop of the command's own and an error the cluster returns end the run alike: the class
    is named with the reason, and no later step or class runs. The copy is said to be kept
    only when it exists.
    """
    from weaviate.exceptions import WeaviateBaseError

    for plan in plans:
        try:
            run.execute(plan)
        except (MigrationError, WeaviateBaseError) as stop:
            _complain(f"Stopped at class '{plan.name}': {stop}")
            copy = copy_name(plan.name)
            kept = f"'{copy}' is kept. " if run.holds(copy) else ""
            _complain(f"{kept}Fix the cause and run the command again.")
            return 1
    return 0


def migrate(
    client: weaviate.WeaviateClient, collections: Sequence[str] | None, *, dry_run: bool
) -> int:
    """Migrate *collections*, or every class that needs it when none is named.

    Every class is planned, and every refusal found, before anything is written; an error the
    cluster returns while planning stops the run there too, naming the class. A dry run stops
    there: it prints each class's action and each tenant it would read, and writes nothing.

    Args:
        client: A connected client; the caller owns it and closes it.
        collections: The classes to migrate, each with its first letter in either case
            (see :func:`normalise_class_name`); ``None`` or empty selects every class that
            needs it (see :func:`select_classes`).
        dry_run: Report and change nothing.

    Returns:
        ``0`` when every selected class ends migrated or up to date (for a dry run: when the
        refusal checks pass); ``1`` on any refusal or stop.
    """
    run = _Migration(client)
    try:
        plans = run.plan(collections, count=dry_run)
    except MigrationError as refused:
        _complain(str(refused))
        return 1
    if not plans:
        _say("Nothing needs migrating.")
        return 0
    if dry_run:
        for plan in plans:
            _report(plan)
    refusals = [refusal for plan in plans for refusal in plan.refusals]
    for refusal in refusals:
        _complain(refusal)
    if refusals:
        return 1
    return 0 if dry_run else _execute_all(run, plans)


class _Arguments(BaseModel):
    """The parsed command line."""

    url: str
    api_key_env: str | None = None
    collection: list[str] | None = None
    dry_run: bool = False


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=MIGRATE_COMMAND,
        description=(
            "Rebuild Weaviate classes created by an older version of the backend so that "
            "their filter properties match whole values, keeping every object id, property "
            "and vector. Nothing is re-embedded. Run it with every team on the cluster stopped."
        ),
        allow_abbrev=False,
    )
    parser.add_argument("--url", required=True, help="The cluster URL.")
    parser.add_argument(
        "--api-key-env",
        metavar="VAR",
        help="The environment variable holding the API key. Omit for an unauthenticated cluster.",
    )
    parser.add_argument(
        "--collection",
        action="append",
        metavar="NAME",
        help="A class to migrate; repeat for several. Default: every class that needs it.",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Report what would be done, and change nothing."
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse *argv*, connect, :func:`migrate`, and close the client whatever happens.

    The API key is read from the environment variable ``--api-key-env`` names, and from
    nowhere else; it is never printed.

    Returns:
        The exit code: ``1`` when that variable is unset or empty, else :func:`migrate`'s.
    """
    args = _Arguments.model_validate(vars(_parser().parse_args(argv)))
    api_key: str | None = None
    if args.api_key_env is not None:
        api_key = os.environ.get(args.api_key_env) or None
        if api_key is None:
            _complain(
                f"The environment variable {args.api_key_env}, named by --api-key-env, "
                "is not set or is empty."
            )
            return 1
    client = _connect_weaviate(ClusterKey.from_url("weaviate", args.url, api_key))
    try:
        return migrate(client, args.collection, dry_run=args.dry_run)
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
