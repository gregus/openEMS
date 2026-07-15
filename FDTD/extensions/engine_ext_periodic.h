/*
*	Copyright (C) 2026 openEMS contributors
*
*	This program is free software: you can redistribute it and/or modify
*	it under the terms of the GNU General Public License as published by
*	the Free Software Foundation, either version 3 of the License, or
*	(at your option) any later version.
*
*	This program is distributed in the hope that it will be useful,
*	but WITHOUT ANY WARRANTY; without even the implied warranty of
*	MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
*	GNU General Public License for more details.
*
*	You should have received a copy of the GNU General Public License
*	along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#ifndef ENGINE_EXT_PERIODIC_H
#define ENGINE_EXT_PERIODIC_H

#include "engine_extension.h"
#include "FDTD/engine_sinecosine.h"

class Operator_Ext_Periodic;

//! Engine side of the periodic (Bloch/unit-cell) boundary extension.
/*!
  Couples the two opposite faces of the periodic axis every timestep. Grid A is the
  cosine (real) field, grid B the sine (imaginary) field; together they represent the
  complex field, and the coupling applies the real rotation equivalent to a complex
  Bloch phase multiply exp(-j*phase) across one period.

  Only the field components tangential to the periodic face are wrapped; the normal
  components are updated correctly by the interior kernel and need no coupling.
*/
class Engine_Ext_Periodic : public Engine_Extension
{
public:
	Engine_Ext_Periodic(Operator_Ext_Periodic* op_ext);
	virtual ~Engine_Ext_Periodic();

	virtual void SetEngine(Engine* eng);

	//! Wrap E right after the interior update, BEFORE stateful boundary extensions (UPML)
	//! run their completion pass -- their internal state on the wrap planes must evolve
	//! from Bloch-consistent fields, or it slowly diverges and pumps energy.
	virtual void DoPostVoltageUpdates() {WrapVoltages();}
	//! Idempotent re-wrap after all extensions; guards against Apply-phase writes on the faces.
	virtual void Apply2Voltages() {WrapVoltages();}
	//! See DoPostVoltageUpdates.
	virtual void DoPostCurrentUpdates() {WrapCurrents();}
	//! See Apply2Voltages.
	virtual void Apply2Current() {WrapCurrents();}

protected:
	//! Overwrite the (invalid) min-face tangential E with the max-face value * exp(+j*phase).
	void WrapVoltages();
	//! Overwrite the (not-updated) max-face H (all components) with the min-face value * exp(-j*phase).
	void WrapCurrents();

	Operator_Ext_Periodic* m_Op_pbc;
	Engine_SineCosine* m_Eng_sc; //!< typed dual-grid engine pointer

	int m_ny, m_nyP, m_nyPP;
	unsigned int m_LineNr_max;
	unsigned int m_numLines[2];
	double m_cos, m_sin;
};

#endif // ENGINE_EXT_PERIODIC_H
