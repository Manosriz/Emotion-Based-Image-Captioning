import React from 'react';
import { Routes, Route, useLocation } from 'react-router-dom';
import HomePage from './pages/HomePage';
import ScanlinesPage from './pages/ScanlinesPage';
import ArchivesPage from './pages/ArchivesPage';
import SystemPage from './pages/SystemPage';
import Header from './components/Header';

function App() {
  const location = useLocation();
  
  return (
    <div className="min-h-screen bg-[#0a0a14] text-[#0088ff] relative">
      <div className="noise"></div>
      <div className="absolute inset-0 hero-gradient"></div>
      <div className="absolute inset-0 grid-background"></div>
      <div className="absolute inset-0 cyber-circuit"></div>
      <div className="cyber-scanline"></div>
      
      <Header currentPath={location.pathname} />
      
      <Routes>
        <Route path="/" element={<HomePage />} />
        <Route path="/scanlines" element={<ScanlinesPage />} />
        <Route path="/archives" element={<ArchivesPage />} />
        <Route path="/system" element={<SystemPage />} />
      </Routes>
    </div>
  );
}

export default App;