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

#include "operator_ext_periodic.h"
#include "engine_ext_periodic.h"

using std::cerr;
using std::endl;

Operator_Ext_Periodic::Operator_Ext_Periodic(Operator* op) : Operator_Extension(op)
{
	Initialize();
}

Operator_Ext_Periodic::~Operator_Ext_Periodic()
{
}

Operator_Ext_Periodic::Operator_Ext_Periodic(Operator* op, Operator_Ext_Periodic* op_ext) : Operator_Extension(op, op_ext)
{
	Initialize();
	m_phase = op_ext->m_phase;
	SetDirection(op_ext->m_ny);
}

Operator_Extension* Operator_Ext_Periodic::Clone(Operator* op)
{
	return new Operator_Ext_Periodic(op, this);
}

void Operator_Ext_Periodic::Initialize()
{
	m_ny = -1;
	m_nyP = -1;
	m_nyPP = -1;
	m_LineNr_max = 0;
	m_numLines[0] = 0;
	m_numLines[1] = 0;
	m_phase = 0.0;
}

void Operator_Ext_Periodic::SetDirection(int ny)
{
	if ((ny<0) || (ny>2))
		return;
	m_ny = ny;
	m_nyP = (ny+1)%3;
	m_nyPP = (ny+2)%3;
	m_LineNr_max = m_Op->GetNumberOfLines(m_ny,true)-1;
	m_numLines[0] = m_Op->GetNumberOfLines(m_nyP,true);
	m_numLines[1] = m_Op->GetNumberOfLines(m_nyPP,true);
}

bool Operator_Ext_Periodic::BuildExtension()
{
	if (m_ny<0)
	{
		cerr << "Operator_Ext_Periodic::BuildExtension: Warning, extension not initialized! Use SetDirection!! Abort build!!" << endl;
		return false;
	}
	return true;
}

Engine_Extension* Operator_Ext_Periodic::CreateEngineExtention()
{
	Engine_Ext_Periodic* eng_ext = new Engine_Ext_Periodic(this);
	return eng_ext;
}

void Operator_Ext_Periodic::ShowStat(std::ostream &ostr) const
{
	Operator_Extension::ShowStat(ostr);
	std::string XYZ[3] = {"x","y","z"};
	ostr << " Periodic axis\t\t: " << XYZ[m_ny] << endl;
	ostr << " Bloch phase shift\t: " << m_phase << " rad" << endl;
}
