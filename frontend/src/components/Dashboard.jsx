import { useStore } from '../store/useStore';
import PatientCard from './PatientCard';
import SurvivalPlot from './SurvivalPlot'; // <-- Add this import

export default function Dashboard() {
  const { selectedPatients } = useStore();

  if (selectedPatients.length === 0) {
    return (
      <main className="flex-1 flex flex-col items-center justify-center p-8 text-center">
        <div className="w-24 h-24 rounded-full border-4 border-dashed border-slate-700 flex items-center justify-center mb-6">
          <span className="text-slate-600 text-4xl">+</span>
        </div>
        <h2 className="text-2xl font-bold text-slate-300 mb-2">No Patient Selected</h2>
        <p className="text-slate-500 max-w-md">
          Select a patient from the sidebar to load their multimodal evidence profile and generate survival forecasts.
        </p>
      </main>
    );
  }

  return (
    <main className="flex-1 p-8 overflow-y-auto">
      <div className="max-w-6xl mx-auto">
        <h1 className="text-3xl font-bold mb-8 text-white">Patient Analysis</h1>
        
        {/* The Master PyTorch Graph */}
        <SurvivalPlot /> 
        
        {/* The Evidence Cards */}
        <div className="space-y-6">
          {selectedPatients.map(id => (
            <PatientCard key={id} patientId={id} />
          ))}
        </div>
      </div>
    </main>
  );
}