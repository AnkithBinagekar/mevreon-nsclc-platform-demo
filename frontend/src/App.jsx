import Sidebar from './components/Sidebar';
import Dashboard from './components/Dashboard';

function App() {
  return (
    <div className="flex h-screen w-full overflow-hidden bg-slate-950 text-slate-200 font-sans">
      <Sidebar />
      <Dashboard />
    </div>
  );
}

export default App;