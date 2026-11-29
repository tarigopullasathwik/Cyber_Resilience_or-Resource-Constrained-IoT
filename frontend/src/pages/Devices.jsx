import { useEffect, useState } from "react";
import { Radio, Server, ShieldAlert, Wifi, WifiOff } from "lucide-react";
import { api, telemetrySocketUrl } from "../api";
import { useFetch } from "../hooks";
import { Badge, Button, DataTable, EmptyState, ErrorNotice, Field, LoadingBlock, Panel, Progress } from "../components/ui";
import { formatNumber } from "../lib/format";

export default function Devices() {
  const devices = useFetch("/api/devices", { poll: 5000 });
  const summary = useFetch("/api/devices/summary", { poll: 5000 });
  const telemetry = useFetch("/api/telemetry/status", { poll: 5000 });
  const recent = useFetch("/api/telemetry/recent?limit=40", { poll: 5000 });
  const [error, setError] = useState(null);
  const [registerId, setRegisterId] = useState("");
  const [live, setLive] = useState([]);

  useEffect(() => {
    let socket;
    try {
      socket = new WebSocket(telemetrySocketUrl());
      socket.onmessage = (event) => {
        try {
          const message = JSON.parse(event.data);
          if (message.type === "telemetry") {
            setLive((current) => [message.event, ...current].slice(0, 40));
          }
        } catch {
          // ignore malformed frames
        }
      };
    } catch {
      socket = null;
    }
    return () => {
      if (socket) socket.close();
    };
  }, []);

  const register = async () => {
    if (!registerId.trim()) return;
    setError(null);
    try {
      await api.registerDevice({ device_id: registerId.trim() });
      await devices.refresh();
      setRegisterId("");
    } catch (exc) {
      setError(exc);
    }
  };

  const sendHeartbeat = async (deviceId) => {
    setError(null);
    try {
      await api.telemetryHeartbeat({ device_id: deviceId });
      await devices.refresh();
      await telemetry.refresh();
    } catch (exc) {
      setError(exc);
    }
  };

  return (
    <div className="space-y-4">
      {error && <ErrorNotice error={error} onRetry={() => setError(null)} />}
      <div className="grid gap-4 md:grid-cols-4">
        <Panel title="Telemetry status" subtitle="Honest state: no synthetic traffic is generated.">
          <div className="space-y-2 text-[11.5px]">
            <div className="flex items-center justify-between">
              <span className="text-slate-500">State</span>
              <Badge tone={telemetry.data?.status === "connected" ? "green" : "amber"} dot>
                {telemetry.data?.status || "waiting_for_telemetry"}
              </Badge>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-500">Events received</span>
              <span className="font-mono text-slate-200">{formatNumber(telemetry.data?.total_events || 0)}</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-500">Anomalous events</span>
              <span className="font-mono text-threat">{formatNumber(telemetry.data?.anomalous_events || 0)}</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-500">Connected devices</span>
              <span className="font-mono text-slate-200">{formatNumber(telemetry.data?.connected_devices || 0)}</span>
            </div>
            <p className="pt-1 text-[10px] text-slate-600">{telemetry.data?.message}</p>
          </div>
        </Panel>
        <Panel title="Device registry" subtitle="Devices appear only after registration or telemetry.">
          <div className="space-y-2 text-[11.5px]">
            <div className="flex items-center justify-between"><span className="text-slate-500">Total</span><span className="font-mono">{formatNumber(summary.data?.total || 0)}</span></div>
            <div className="flex items-center justify-between"><span className="text-slate-500">Connected</span><span className="font-mono text-normal">{formatNumber(summary.data?.connected || 0)}</span></div>
            <div className="flex items-center justify-between"><span className="text-slate-500">Stale</span><span className="font-mono text-suspicious">{formatNumber(summary.data?.stale || 0)}</span></div>
            <div className="flex items-center justify-between"><span className="text-slate-500">Offline</span><span className="font-mono text-threat">{formatNumber(summary.data?.offline || 0)}</span></div>
          </div>
        </Panel>
        <Panel title="Register a device" subtitle="Manual registration; status stays unknown until a heartbeat or telemetry arrives.">
          <div className="flex gap-2">
            <input className="input flex-1" placeholder="device-id" value={registerId} onChange={(e) => setRegisterId(e.target.value)} />
            <Button onClick={register} disabled={!registerId.trim()}>Register</Button>
          </div>
        </Panel>
        <Panel title="MQTT bridge" subtitle="Optional; requires paho-mqtt.">
          <div className="space-y-2 text-[11.5px]">
            <div className="flex items-center justify-between">
              <span className="text-slate-500">State</span>
              <Badge tone={telemetry.data?.mqtt?.state === "connected" ? "green" : "amber"} dot>
                {telemetry.data?.mqtt?.state || "disconnected"}
              </Badge>
            </div>
            <Button variant="ghost" onClick={() => api.mqttConnect({}).catch(setError)}>Connect</Button>
            <Button variant="ghost" onClick={() => api.mqttDisconnect().catch(setError)}>Disconnect</Button>
          </div>
        </Panel>
      </div>

      <Panel title="Device registry" subtitle="Status is derived from last-seen timestamps, never asserted." flush>
        {devices.loading && !devices.data ? (
          <div className="p-4"><LoadingBlock rows={4} /></div>
        ) : (
          <DataTable
            columns={[
              { key: "id", label: "Device", render: (row) => <span className="font-mono text-slate-200">{row.id}</span> },
              { key: "name", label: "Name", render: (row) => row.name },
              { key: "type", label: "Type", render: (row) => row.type },
              { key: "criticality", label: "Criticality", render: (row) => <Badge tone={row.criticality === "critical" ? "red" : "neutral"}>{row.criticality}</Badge> },
              { key: "status", label: "Connection", render: (row) => <Badge tone={row.connection_status === "connected" ? "green" : row.connection_status === "stale" ? "amber" : "neutral"} dot>{row.connection_status}</Badge> },
              { key: "last_seen", label: "Last seen", render: (row) => row.last_seen ? new Date(row.last_seen).toLocaleString() : "never" },
              { key: "telemetry", label: "Events", align: "right", render: (row) => formatNumber(row.telemetry_count || 0) },
              { key: "risk", label: "Risk", align: "right", render: (row) => (row.risk_score || 0).toFixed(3) },
              { key: "actions", label: "", align: "right", render: (row) => <Button variant="ghost" className="!px-2 !py-1 !text-[9px]" onClick={() => sendHeartbeat(row.id)}>Heartbeat</Button> },
            ]}
            rows={devices.data || []}
            empty="No devices registered. Devices appear only after registration or real telemetry."
          />
        )}
      </Panel>

      <div className="grid gap-4 xl:grid-cols-2">
        <Panel title="Live stream" subtitle="Events broadcast over WebSockets as they are received.">
          <div className="max-h-[360px] space-y-1.5 overflow-auto">
            {live.length === 0 && <EmptyState icon={Radio} title="Waiting for telemetry" description="No live events yet. Send a POST to /api/telemetry or connect an MQTT broker." />}
            {live.map((event) => (
              <div key={event.id} className="flex items-center gap-2 rounded-md border border-line/40 px-2 py-1.5 text-[10.5px]">
                <span className={event.is_anomalous ? "text-threat" : "text-normal"}>{event.is_anomalous ? "ALERT" : "ok"}</span>
                <span className="font-mono text-slate-300">{event.device_id}</span>
                <span className="ml-auto font-mono text-slate-500">{(event.score ?? 0).toFixed(3)}</span>
                <Badge tone={event.severity === "critical" ? "red" : event.severity === "high" ? "amber" : "neutral"}>{event.severity}</Badge>
              </div>
            ))}
          </div>
        </Panel>
        <Panel title="Recent events" subtitle="Persisted telemetry, newest first.">
          <div className="max-h-[360px] space-y-1.5 overflow-auto">
            {(recent.data || []).length === 0 && <EmptyState icon={WifiOff} title="No events" description="Persisted telemetry will appear here." />}
            {(recent.data || []).map((event) => (
              <div key={event.id} className="flex items-center gap-2 rounded-md border border-line/40 px-2 py-1.5 text-[10.5px]">
                <span className={event.is_anomalous ? "text-threat" : "text-slate-400"}>{event.is_anomalous ? "ALERT" : "ok"}</span>
                <span className="font-mono text-slate-300">{event.device_id}</span>
                <span className="ml-auto font-mono text-slate-500">{(event.score ?? 0).toFixed(3)}</span>
              </div>
            ))}
          </div>
        </Panel>
      </div>
    </div>
  );
}
