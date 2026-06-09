class Agent:
    def reset(self, task_info):
        self.task_info = task_info
        self.services = {svc["alias"]: svc for svc in task_info.get("services", [])}
        self.roles = {name: svc.get("role", "") for name, svc in self.services.items()}
        self.base = {name: int(svc.get("base_replicas", 1)) for name, svc in self.services.items()}
        self.max_rep = {name: int(svc.get("max_replicas", self.base.get(name, 1))) for name, svc in self.services.items()}
        self.deps = {name: list(svc.get("dependencies", [])) for name, svc in self.services.items()}
        self.parents = {name: [] for name in self.services}
        for src, deps in self.deps.items():
            for dst in deps:
                if dst in self.parents:
                    self.parents[dst].append(src)

        self.used = set()
        self.last_action = {}
        self.last_probe = {}
        self.probed = set()
        self.scores = {name: 0.0 for name in self.services}

    def _cooldown(self, atype):
        return {
            "SCALE": 4,
            "ROLLBACK_RELEASE": 12,
            "ROLLBACK_CONFIG": 10,
            "RESTART": 8,
            "CIRCUIT_BREAK": 6,
            "SET_TIMEOUT": 5,
            "WARM_CACHE": 5,
            "REBUILD_INDEX": 16,
            "DRAIN_QUEUE": 7,
            "THROTTLE": 6,
            "DIAGNOSTIC_PROBE": 5,
        }.get(atype, 4)

    def _allowed(self, atype, target, t):
        key = (atype, target)
        return t >= self.last_action.get(key, -999) + self._cooldown(atype)

    def _mark(self, action, t):
        atype = action.get("type", "NOOP")
        target = action.get("target", "")
        if atype != "NOOP":
            self.last_action[(atype, target)] = t
            self.used.add((atype, target))
        return action

    def _action(self, atype, target, t, value=None, once=False):
        if target not in self.services:
            return None
        if once and (atype, target) in self.used:
            return None
        if not self._allowed(atype, target, t):
            return None
        action = {"type": atype, "target": target}
        if value is not None:
            action["value"] = value
        return self._mark(action, t)

    def _scale(self, target, t, extra=3, once=True):
        if target not in self.services:
            return None
        value = min(self.max_rep[target], self.base[target] + extra)
        if value <= self.base[target]:
            return None
        return self._action("SCALE", target, t, value=value, once=once)

    def _svc_score(self, item):
        lat = item.get("latency_bucket", 0)
        err = item.get("error_bucket", 0)
        sat = item.get("saturation_bucket", 0)
        que = item.get("queue_bucket", 0)
        stale = min(2, int(item.get("stale_steps", 0)))
        missing = len(item.get("missing_fields", []))
        return 1.15 * err + 1.0 * lat + 0.9 * sat + 0.95 * que - 0.25 * stale - 0.15 * missing

    def _health_maps(self, observation):
        by_service = {}
        for item in observation.get("health", []):
            name = item.get("service")
            if isinstance(name, str) and name in self.services:
                by_service[name] = item
                new_score = self._svc_score(item)
                self.scores[name] = max(new_score, self.scores.get(name, 0.0) * 0.72 + new_score * 0.28)
        return by_service

    def _worst(self, by_service, role=None, field=None):
        candidates = []
        for name in self.services:
            if role and self.roles.get(name) != role:
                continue
            item = by_service.get(name, {})
            val = item.get(field, 0) if field else self.scores.get(name, 0.0)
            candidates.append((val, self.scores.get(name, 0.0), name))
        if not candidates:
            return None
        candidates.sort(reverse=True)
        return candidates[0][2]

    def _hint_action(self, result, t):
        hint = result.get("action_hint", "")
        target = result.get("source_hint") or result.get("target")
        probed = result.get("target")
        conf = int(result.get("confidence_bucket", 0))
        pressure = int(result.get("pressure_bucket", 0))
        if target not in self.services:
            target = probed if probed in self.services else None
        if not target or conf < 2 or pressure < 1:
            return None

        if hint == "rollback_release" and conf >= 3:
            return self._action("ROLLBACK_RELEASE", target, t, once=True)
        if hint == "rollback_config" and conf >= 3:
            return self._action("ROLLBACK_CONFIG", target, t, once=True)
        if hint == "restart_scale":
            action = self._action("RESTART", target, t, once=True)
            return action or self._scale(target, t, extra=3, once=True)
        if hint == "storage_index":
            store = target if self.roles.get(target) == "store" else self._worst({}, role="store")
            action = self._action("REBUILD_INDEX", store, t, once=True)
            return action or self._action("SET_TIMEOUT", probed if probed in self.services else target, t, value=1000, once=True)
        if hint == "queue_drain":
            action = self._action("DRAIN_QUEUE", "svc_08", t, once=True)
            return action or self._scale("svc_09", t, extra=4, once=True)
        if hint == "cache_warm":
            action = self._action("WARM_CACHE", "svc_07", t, once=True)
            return action or self._action("THROTTLE", "svc_00", t, value=12, once=True)
        if hint == "timeout_circuit":
            action = self._action("CIRCUIT_BREAK", target, t, once=True)
            return action or self._action("SET_TIMEOUT", target, t, value=1000, once=True)
        if hint == "scale_throttle":
            action = self._scale("svc_00", t, extra=4, once=True)
            return action or self._scale(target, t, extra=3, once=True)
        return None

    def _probe_target(self, by_service, t, global_bucket):
        if t < 4 or global_bucket < 2:
            return None
        ranked = sorted(self.services, key=lambda name: self.scores.get(name, 0.0), reverse=True)
        for name in ranked[:5]:
            if self.scores.get(name, 0.0) < 4.2:
                continue
            if t < self.last_probe.get(name, -999) + 8:
                continue
            if len(self.probed) >= 4 and name in self.probed:
                continue
            return name
        return None

    def act(self, observation):
        t = int(observation.get("time", 0))
        global_bucket = int(observation.get("global_health_bucket", 0))
        traffic_bucket = int(observation.get("traffic_bucket", 0))
        by_service = self._health_maps(observation)

        for result in observation.get("probe_results", []):
            action = self._hint_action(result, t)
            if action:
                return action

        queue_target = self._worst(by_service, field="queue_bucket")
        queue_val = by_service.get(queue_target, {}).get("queue_bucket", 0) if queue_target else 0
        if queue_val >= 4:
            action = self._action("DRAIN_QUEUE", "svc_08", t, once=True)
            if action:
                return action
            action = self._scale("svc_09", t, extra=4, once=True)
            if action:
                return action

        cache_item = by_service.get("svc_07", {})
        if self.roles.get("svc_07") == "cache" and (
            cache_item.get("error_bucket", 0) >= 3 or cache_item.get("saturation_bucket", 0) >= 4 or self.scores.get("svc_07", 0.0) >= 8
        ):
            action = self._action("WARM_CACHE", "svc_07", t, once=True)
            if action:
                return action

        for store in [name for name in self.services if self.roles.get(name) == "store"]:
            item = by_service.get(store, {})
            if self.scores.get(store, 0.0) >= 8.5 and item.get("latency_bucket", 0) >= 3 and t >= 8:
                action = self._action("REBUILD_INDEX", store, t, once=True)
                if action:
                    return action

        target = self._worst(by_service) or "svc_00"
        target_item = by_service.get(target, {})
        if global_bucket >= 3:
            probe = self._probe_target(by_service, t, global_bucket)
            if probe and self._allowed("DIAGNOSTIC_PROBE", probe, t):
                self.last_probe[probe] = t
                self.probed.add(probe)
                return self._mark({"type": "DIAGNOSTIC_PROBE", "target": probe}, t)

        if global_bucket >= 4:
            action = self._scale("svc_00", t, extra=3, once=True)
            if action:
                return action

        if traffic_bucket >= 4 or target_item.get("saturation_bucket", 0) >= 4:
            scale_target = target
            if self.roles.get(scale_target) in {"store", "queue", "cache"} and "svc_00" in self.services:
                scale_target = "svc_00"
            action = self._scale(scale_target, t, extra=3, once=True)
            if action:
                return action

        if target_item.get("error_bucket", 0) >= 4 and target_item.get("latency_bucket", 0) >= 3 and t >= 10:
            if self.roles.get(target) == "api":
                action = self._action("SET_TIMEOUT", target, t, value=1000, once=True)
                if action:
                    return action
            if self.roles.get(target) == "worker":
                action = self._action("RESTART", target, t, once=True)
                if action:
                    return action

        if t > 30 and global_bucket >= 3:
            action = self._action("THROTTLE", "svc_00", t, value=10, once=True)
            if action:
                return action

        return {"type": "NOOP"}
