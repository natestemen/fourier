import Fourier.StaircaseStripBoxHeader
import Fourier.StaircaseStripTableau

/-!
# From a legal strip extension to the ordinary box tape

The answer has one one-based coordinate pair per tableau letter.
Unused reservations remain blank. All unreserved cells on either tape
are arbitrary spectators.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Peel.Box.Lane
open CliffordT CliffordT.Boolean Contents Strip Young Young.StripSeed Triangular FiniteExterior
open RectangleSchedule.UnitGrid.Chunks

abbrev size (b : ℕ) := sizeBits b+sizeBits b
abbrev Fields (h b : ℕ) := Fin h → Bits (size b)
abbrev extra (a : Plan) (z h b : ℕ) := z+cost (a.d+1)+h*size b

variable {a : Plan} {z h r b m n l k : ℕ} {s : Orientation} {κ : Shape m} {ν : Shape n}
  (p : Fin r → Refs z (a.d+1)) (c : Fin z) (le : sizeBits b ≤ a.d+1) (f : Fin l ↪ Fin h)

def panel (a : Plan) (x : Bits z) (y : Fields h b) := Bank.state (cost (a.d+1)) x y

def script (p : Fin r → Refs z (a.d+1)) (c : Fin z) (le : sizeBits b ≤ a.d+1)
    (f : Fin l ↪ Fin h) : Circuit (Tape.wires a (extra a z h b) r h) :=
  Array.onTape a (extra a z h b) r h
    (Array.run (readout p c le) ((List.finRange l).map f))

theorem gates : (script p c le f).length ≤ l*(r*(1023*(a.d+1)+120)+17*sizeBits b) := by
  refine (Array.onTape_length _).trans_le ?_
  refine (Array.length _ _).trans_le ?_
  rw [List.length_map,List.length_finRange]
  exact Nat.mul_le_mul_left _ (readout_price _ _ _)

variable (len : n = m+k) (e : k ≤ l)

def fill (len : n = m+k) (e : k ≤ l) (y : Fields h b) (U : Tableau ν) : Fields h b :=
  Function.extend (Tape.take f e)
    (fun j => Binary.pair b (plus (U.box ((band m n k len.ge).slot j)))) y

theorem done (v : StripSeed.Valid s κ.val ν.val) (o : ℕ) (D : Stock a r)
    (x : Bits z) (w : Tape.words h a.d) (y : Fields h b)
    (loaded : ∀ i, (p i).Loaded x (line (Diagram.turn s ν.val) a.d o i))
    (flag : x c = Sign.vertical s) (room : Diagram.count s ν.val ≤ r)
    (offset : ν.val.card ≤ o) (grid : o+ν.val.card+r < 2^a.d) (cap : ν.val.card ≤ b)
    (free : ∀ i, w (f i) = fun _ => false) (blank : ∀ i, y (f i) = fun _ => false)
    {T : Tableau κ} {U : Tableau ν} (pre : Extends T U) :
    eval (script p c le f) (Tape.frame D (panel a x y) s
        (Tape.write (Tape.take f e) w (Diagram.suffix s len o U))) =
      Tape.frame D (panel a x (fill f len e y U)) s w := by
  apply Array.onTape_at
  have nd := (List.nodup_finRange l).map f.injective
  apply Array.action (readout p c le) _ nd x
    (Tape.write (Tape.take f e) w (Diagram.suffix s len o U)) w y (fill f len e y U)
  · intro i hi
    obtain ⟨j,_,rfl⟩ := List.mem_map.mp hi
    rw [free,blank]
    by_cases hit : f j ∈ Set.range (Tape.take f e)
    · obtain ⟨t,eq⟩ := hit
      rw [← eq,Tape.written,fill,(Tape.take f e).injective.extend_apply]
      let u := U.box ((band m n k len.ge).slot t)
      have ins : u ∈ ν.val.cells \ κ.val.cells := pre.skew_mem _ (Nat.le_add_right m t.val)
      exact cell c le loaded flag v room offset grid cap (some u) (by simpa using ins)
    · rw [Tape.untouched _ _ _ hit,fill,Function.extend_apply' _ _ _ hit,free,blank]
      have zero : Binary.pair b (coord none) = fun _ => false := by
        funext j
        cases j using Fin.addCases <;>
          simp only [coord,Binary.pair,Binary.number,Fin.append_left,Fin.append_right,Pack.zero]
      have eq := cell c le loaded flag v room offset grid cap none (by simp)
      rw [zero] at eq
      exact eq
  · intro i hi
    have off : i ∉ Set.range (Tape.take f e) := by
      rintro ⟨j,rfl⟩
      exact hi (List.mem_map.mpr ⟨j.castLE e,List.mem_finRange _,rfl⟩)
    rw [Tape.untouched _ _ _ off,fill,Function.extend_apply' _ _ _ off]
    exact ⟨rfl,rfl⟩

end Fourier.Staircase.Peel.Box.Lane
