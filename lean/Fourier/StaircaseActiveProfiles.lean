import Fourier.StaircaseActiveDecode

/-!
# Exact wiring of the two run lists and the mask

The two independent histograms carry their own areas. Both the
entering and departing words place the mask at the very same pins
of the list-based processor. No query into its scratch bank is used.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active
open CliffordT DiagramWindow Budget RectangleSchedule.UnitGrid.Chunks Cauchy.Cuts
open FiniteExterior

variable {α : Type} {m n : ℕ} {X : Input α} {D : α → YoungDiagram}
    {a : Plan} {A : α → Runs.ListAt a}

def Axes.profile (U : Axes X m D) (H : Room X m) (width : X.width = a.d)
    (room : a.K-1 ≤ X.cap) (normal : ∀ z, Runs.Move.Normal (D z) (A z))
    (reads : ∀ z, Runs.Describes a (D z) (A z)) :
    X.Emits (fun z => Runs.code a (D z) (A z)) :=
  let heights := U.heights H normal room
  let widths := U.widths H normal room
  let area := heights.dot widths
  ((area.append (heights.work.append widths.work)).rewire X.lib
    (by have := X.big;omega) _ (by
      intro j
      cases j using Fin.addCases with
      | left i =>
        refine .inl ⟨(i.cast width.symm).castAdd _,fun z => ?_⟩
        simp only [Runs.code,Fin.append_left,Active.area (reads z)]
        exact same_bit (i := i) (j := i.cast width.symm) rfl _
      | right j =>
        obtain ⟨⟨i,b,t⟩,rfl⟩ := (Runs.fields a).surjective j
        let j := finProdFinEquiv (i,t.cast width.symm)
        cases b with
        | false =>
          refine .inl ⟨Fin.natAdd _ (j.castAdd _),fun z => ?_⟩
          simp only [Runs.code,Fin.append_right,Fin.append_left,Function.comp_apply,
            Equiv.symm_apply_apply,Runs.number,Bool.false_eq_true,↓reduceIte,j,pack,Binary.field_at]
          exact same_bit (i := t) (j := t.cast width.symm) rfl _
        | true =>
          refine .inl ⟨Fin.natAdd _ (Fin.natAdd _ j),fun z => ?_⟩
          simp only [Runs.code,Fin.append_right,Function.comp_apply,Equiv.symm_apply_apply,
            Runs.number,↓reduceIte,j,pack,Binary.field_at]
          exact same_bit (i := t) (j := t.cast width.symm) rfl _))

variable (a : Plan) (o : ℕ) (hd : 0 < a.d)

def padded (mask : Bits (2^a.height)) :=
  Source.pad (Port.Lists.pad a o hd) (Port.seat a (Port.Phase.room a) mask)

def packet (banks : Bits (Runs.bits a)) (mask : Bits (2^a.height)) :=
  Port.Lists.label a o hd banks (Port.seat a (Port.Phase.room a) mask)

def locate (j : Fin (2^a.height)) : Fin (Port.Lists.wires a o hd) :=
  (Source.wires
    (Cauchy.Compact.Place.room (Port.Lists.bank a o hd) (extra a) (Runs.job a).size)
    (Source.wires (Port.Lists.pad a o hd) (Port.pins a (Port.Phase.room a) j))).castAdd _

theorem read_mask (banks : Bits (Runs.bits a)) (mask : Bits (2^a.height)) (j) :
    packet a o hd banks mask (locate a o hd j) = mask j := by
  rw [packet,locate,Port.Lists.label,Fin.append_left,Source.pad_wire,Source.pad_wire,Port.at_pin]

theorem listed {banks : α → Bits (Runs.bits a)} {mask : α → Bits (2^a.height)}
    (e : Reads X.data (fun z => packet a o hd (banks z) (mask z))) :
    Reads X.data mask := by
  intro i
  obtain ⟨j,h⟩ := e (locate a o hd i)
  exact ⟨j,fun z => (h z).trans (read_mask _ _ _ _ _ _)⟩

theorem Wires.pad {l k : ℕ} {x : α → Bits n} {y : α → Bits k} (e : Wires x y) (h : k ≤ l) :
    Wires x (fun z => Source.pad h (y z)) := by
  intro i
  by_cases b : i.val < k
  · simpa only [Source.pad,dif_pos b] using e ⟨i.val,b⟩
  · exact .inr ⟨false,fun z => Source.pad_outside h (y z) i (not_lt.mp b)⟩

theorem Wires.append {l k : ℕ} {x : α → Bits n} {y : α → Bits k} {z : α → Bits l}
    (e : Wires x y) (h : Wires x z) : Wires x (fun a => Fin.append (y a) (z a)) := by
  intro i
  cases i using Fin.addCases with
  | left i => simpa only [Fin.append_left] using e i
  | right i => simpa only [Fin.append_right] using h i

theorem packet_wires (banks : α → Bits (Runs.bits a)) (mask : α → Bits (2^a.height)) :
    Wires (fun z => Fin.append (banks z) (mask z))
      (fun z => packet a o hd (banks z) (mask z)) := by
  unfold packet Port.Lists.label
  refine Wires.append (Wires.pad (Wires.pad ?_ _) _) ?_
  · intro i
    by_cases e : ∃ j, Port.pins a (Port.Phase.room a) j = i
    · obtain ⟨j,rfl⟩ := e
      exact .inl ⟨Fin.natAdd _ j,fun z => by simp only [Port.at_pin,Fin.append_right]⟩
    · exact .inr ⟨false,fun z => Port.elsewhere _ _ _ _ e⟩
  · exact fun j => .inl ⟨j.castAdd _,fun z => (Fin.append_left _ _ _).symm⟩

def mount {banks : α → Bits (Runs.bits a)} {mask : α → Bits (2^a.height)}
    (P : X.Emits banks) (Q : X.Emits mask) :
    X.Emits (fun z => packet a o hd (banks z) (mask z)) :=
  (P.append Q).rewire X.lib (Nat.add_pos_right _ (Nat.two_pow_pos _)) _
    (packet_wires a o hd banks mask)

end Fourier.Staircase.Exchange.OpenRun.Padding.Active
