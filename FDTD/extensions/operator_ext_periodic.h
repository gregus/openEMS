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

#ifndef OPERATOR_EXT_PERIODIC_H
#define OPERATOR_EXT_PERIODIC_H

#include "operator_extension.h"
#include "FDTD/operator.h"

//! Periodic (Bloch/unit-cell) boundary operator extension.
/*!
  Couples the two opposite faces of one axis with a Bloch phase shift, realizing
  E(max) = E(min) * exp(-j*phase). It requires the Engine_SineCosine dual-grid engine,
  which carries the real (cosine) and imaginary (sine) field parts needed to represent
  the complex phase multiply with real arithmetic. One instance is created per periodic
  axis.
*/
class Operator_Ext_Periodic : public Operator_Extension
{
	friend class Engine_Ext_Periodic;
public:
	Operator_Ext_Periodic(Operator* op);
	virtual ~Operator_Ext_Periodic();

	virtual Operator_Extension* Clone(Operator* op);

	//! Define the periodic axis: \a ny = 0,1,2 -> x,y,z
	void SetDirection(int ny);

	//! Set the Bloch phase shift (radians) applied across one period of this axis.
	void SetPhaseShift(double phase) {m_phase = phase;}

	virtual bool BuildExtension();

	virtual Engine_Extension* CreateEngineExtention();

	// v1 is scalar-engine only and not safe for cylindrical / MPI operators.
	virtual bool IsCylinderCoordsSave(bool closedAlpha, bool R0_included) const {UNUSED(closedAlpha); UNUSED(R0_included); return false;}
	virtual bool IsCylindricalMultiGridSave(bool child) const {UNUSED(child); return false;}
	virtual bool IsMPISave() const {return false;}

	virtual std::string GetExtensionName() const {return std::string("Periodic (Bloch) Boundary Extension");}

	virtual void ShowStat(std::ostream &ostr) const;

protected:
	Operator_Ext_Periodic(Operator* op, Operator_Ext_Periodic* op_ext);
	void Initialize();

	int m_ny;        //!< periodic axis (0,1,2)
	int m_nyP, m_nyPP; //!< the two transverse axes
	unsigned int m_LineNr_max; //!< index of the max face along m_ny (numLines-1)
	unsigned int m_numLines[2]; //!< transverse plane size (m_nyP, m_nyPP)
	double m_phase;  //!< Bloch phase shift in radians
};

#endif // OPERATOR_EXT_PERIODIC_H
