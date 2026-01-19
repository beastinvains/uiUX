import { Routes, Route } from "react-router-dom";

import LayoutFull from "./layout/layout";
import LayoutNavbar from "./layout/layoutnav";
import LayoutBg from "./layout/layoutbg";

import Home from "./pages/home";
import About from "./pages/about";
import Login from "./pages/login";
import Signup from "./pages/signup";
import Dashboard from "./pages/Dashboard";

function App() {
  return (
    <Routes>

      {/* BG + NAVBAR */}
      <Route element={<LayoutFull />}>
        <Route path="/" element={<Home />} />
        <Route path="/about" element={<About />} />
      </Route>

      {/* NAVBAR ONLY */}
      <Route element={<LayoutNavbar />}>
        <Route path="/dashboard" element={<Dashboard />} />
      </Route>

      {/* BG ONLY */}
      <Route element={<LayoutBg />}>
        <Route path="/login" element={<Login />} />
        <Route path="/signup" element={<Signup />} />
      </Route>

    </Routes>
  );
}

export default App;
