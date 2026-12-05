import { useCallback, useEffect, useState } from 'react';
import type { EngineStatus } from './types';
import { fetchStatus } from './lib/api';
import { useChat } from './hooks/useChat';
import { ChatView } from './components/ChatView';
import { DiagnosticsPanel } from './components/DiagnosticsPanel';
import { Header } from './components/Header';
import { Sidebar } from './components/Sidebar';

export default function App() {
  const [status, setStatus] = useState<EngineStatus | null>(null);
  const [statusError, setStatusError] = useState<string | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [railOpen, setRailOpen] = useState(false);

  const refreshStatus = useCallback(async () => {
    try {
      setStatus(await fetchStatus());
      setStatusError(null);
    } catch (error) {
      setStatusError((error as Error).message);
    }
  }, []);

  useEffect(() => {
    void refreshStatus();
    const timer = setInterval(refreshStatus, 10_000);
    return () => clearInterval(timer);
  }, [refreshStatus]);

  const chat = useChat(status);

  const openRail = () => {
    setRailOpen(true);
    setSidebarOpen(false);
  };

  return (
    <div className="app-shell">
      <Sidebar
        conversations={chat.conversations}
        activeId={chat.activeId}
        status={status}
        onSelect={(id) => {
          chat.selectConversation(id);
          setSidebarOpen(false);
        }}
        onNew={() => {
          chat.newConversation();
          setSidebarOpen(false);
        }}
        onDelete={chat.deleteConversation}
        onClear={chat.clearAll}
        open={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
      />

      <main className="workspace">
        <Header
          status={status}
          busy={chat.busy}
          onToggleSidebar={() => setSidebarOpen(true)}
          onToggleRail={openRail}
        />
        {statusError && (
          <div className="status-error mono">
            Engine status unavailable: {statusError}. The UI will not guess model state.
          </div>
        )}
        <ChatView
          conversation={chat.active}
          status={status}
          busy={chat.busy}
          settings={chat.settings}
          onSettings={chat.setSettings}
          onSend={chat.send}
          onStop={chat.stop}
          onRegenerate={chat.regenerate}
          onInspect={openRail}
        />
      </main>

      <DiagnosticsPanel status={status} open={railOpen} onClose={() => setRailOpen(false)} />
    </div>
  );
}
