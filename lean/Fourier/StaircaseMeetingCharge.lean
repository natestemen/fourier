import Fourier.StaircaseMeetingBank

/-!
# The compact record of a named edge

The two area increments and signed changes occupy fixed wires in the
hand-off bank. Only the first min(h,K) lines can be occupied on a
run of public length h. Save precisely these wires in the cut.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge
open CliffordT Exterior.Batch Port Cauchy
open Cauchy.Cuts.Runs Cauchy.Cuts.Runs.Move Young.StripSeed Strip Finset

variable (a : FiniteExterior.Plan) (b h : ℕ)

/-- Erase every inactive line above the public reservation. -/
def clipped (s : Orientation) (C : Finset Contents.Cell) : Edges a := fun i =>
  if i.val < h then intervals a b s C i else ⟨0,0,0⟩

variable {a b h} {D E : YoungDiagram} {s : Orientation}

theorem clipped_grows (v : Valid s D E) (cap : E.card ≤ b)
    (room : Nat.sqrt (2*E.card) ≤ a.K) (bits : b < 2^a.d) (le : E.card-D.card ≤ h) :
    Grows a D E (clipped a b h s (E.cells \ D.cells)) := by
  have g := from_changes v cap room bits
  refine ⟨fun i => ?_,g.card,fun j => ?_⟩
  · rw [clipped]
    split
    · exact g.small i
    · exact ⟨le_rfl,Nat.two_pow_pos _⟩
  rw [g.rows]
  refine congrArg (D.rowLen j + ·) (sum_congr rfl fun i _ => ?_)
  rw [clipped]
  split
  · rfl
  · next hi =>
    have w := (Profile.LocalRows.size v cap).trans ((min_le_left _ _).trans le)
    have ne := not_lt.mpr (w.trans (not_lt.mp hi))
    cases s with
    | horizontal =>
      have n : ¬ i.val < (Profile.LocalRows.names (E.cells \ D.cells)).card := by
        rw [Profile.LocalRows.changes] at ne
        exact ne
      simp only [intervals,rows,Profile.LocalRows.index,dif_neg n,changed]
      split <;> split <;> omega
    | vertical =>
      have vt := Young.TransposeBranch.horizontal v
      have lim : E.transpose.card ≤ b := by rwa [Young.TransposeBranch.card_transpose]
      rw [Profile.LocalRows.changes] at ne
      change ¬i.val < (Profile.LocalRows.names (E.transpose.cells \ D.transpose.cells)).card at ne
      rw [intervals,Profile.LocalRows.changes]
      change changed (cols a b (E.transpose.cells \ D.transpose.cells) i) j = _
      simp only [changed,cols,(Profile.LocalRows.positions vt lim i.val).1,
        (Profile.LocalRows.positions vt lim i.val).2]
      simp only [Profile.LocalRows.index,dif_neg ne,
        Profile.LocalRows.missing lim (Nat.le_add_right b i.val)]
      split <;> split <;> omega

variable (a h)
abbrev Fragment :=
  Bool × (Fin a.d ⊕ (Bool × Fin (min h a.K) × Bool × Fin a.d))

def locate : Fragment a h → Fin (HandOff.count a) := fun p =>
  let lane : Fin (one (patch a)) :=
    match p.2 with
    | .inl d => d.castAdd _
    | .inr (low,i,w,d) =>
      Fin.natAdd a.d (fields (patch a)
        (Cuts.index a (low,i.castLE (min_le_right _ _)),w,d))
  HandOff.addr (one a + one (patch a)) (Cauchy.Cuts.Runs.Move.space a) p.1
    (Fin.natAdd (one a) lane)

def support := univ.image (locate a h)

def length := (support a h).card

theorem size : length a h ≤ (2+8*min h a.K)*a.d := by
  unfold length support
  refine card_image_le.trans ?_
  simp only [card_univ,Fragment,Fintype.card_prod,Fintype.card_bool,Fintype.card_sum,Fintype.card_fin]
  exact le_of_eq (by ring)

def wire : Fin (length a h) ↪ Fin (HandOff.count a) :=
  ((support a h).orderIsoOfFin rfl).toEquiv.toEmbedding.trans (Function.Embedding.subtype _)

theorem selected (u : Fragment a h) : locate a h u ∈ Set.range (wire a h) := by
  have m : locate a h u ∈ support a h := mem_image_of_mem _ (mem_univ u)
  obtain ⟨j,k⟩ := ((support a h).orderIsoOfFin rfl).surjective ⟨_,m⟩
  exact ⟨j,congrArg Subtype.val k⟩

def cold (x : Bits (one a)) : Bits (HandOff.count a) :=
  HandOff.pair (d := one a) (r := one (patch a)) _
    (Fin.append x (fun _ => false)) (fun _ => false)

def raw (b : ℕ) (s : Orientation) (C : Finset Contents.Cell) : Bits (HandOff.count a) :=
  loaded a (fun _ => false) C.card (clipped a b h s C)

def packet (b : ℕ) (s : Orientation) (C : Finset Contents.Cell) : Bits (length a h) :=
  raw a h b s C ∘ wire a h

theorem exclusive (b : ℕ) (s : Orientation) (C : Finset Contents.Cell) (x : Bits (one a)) :
    loaded a x C.card (clipped a b h s C) = fun i => cold a x i ^^ raw a h b s C i := by
  funext i
  change Fin (_+_+_) at i
  cases i using Fin.addCases with
  | right i => simp [loaded,raw,cold,HandOff.pair]
  | left i =>
    cases i using Fin.addCases <;> rename_i j <;> cases j using Fin.addCases <;>
      simp only [loaded,raw,cold,HandOff.pair,Fin.append_left,Fin.append_right,
        Bool.false_xor,Bool.xor_false]

theorem empty (b : ℕ) (s : Orientation) (C : Finset Contents.Cell)
    (i : Fin (HandOff.count a)) (miss : i ∉ Set.range (wire a h)) :
    raw a h b s C i = false := by
  have lane (v : Bool) (j : Fin (one (patch a)))
      (off : HandOff.addr (one a + one (patch a)) (Cauchy.Cuts.Runs.Move.space a) v
        (Fin.natAdd (one a) j) ∉ Set.range (wire a h)) (n : ℕ) (r : Bool) :
      phase a n (changes a (clipped a b h s C) r) j = false := by
    change Fin (_+_) at j
    cases j using Fin.addCases with
    | left d => exact (off (selected a h (v,.inl d))).elim
    | right u =>
      obtain ⟨⟨k,w,d⟩,rfl⟩ := (fields (patch a)).surjective u
      obtain ⟨⟨l,z⟩,rfl⟩ := (Cuts.index a).surjective k
      have ge : ¬ z.val < h := fun lt => off (selected a h (v,.inr (l,
        ⟨z.val,lt_min lt z.isLt⟩,w,d)))
      simp only [Cauchy.Cuts.Runs.Move.phase,Fin.append_right,Function.comp_apply,Equiv.symm_apply_apply,
        changes,clipped,if_neg ge]
      simp [number,edge,Compact.binary_zero,patch]
  change Fin (_+_+_) at i
  cases i using Fin.addCases with
  | right i => simp [raw,loaded,HandOff.pair]
  | left i =>
    cases i using Fin.addCases with
    | left j =>
      cases j using Fin.addCases with
      | left j => simp only [raw,loaded,HandOff.pair,Fin.append_left]
      | right j =>
        simp only [raw,loaded,HandOff.pair,Fin.append_left,Fin.append_right]
        exact lane false j miss _ _
    | right j =>
      cases j using Fin.addCases with
      | left j => simp only [raw,loaded,HandOff.pair,Fin.append_left,Fin.append_right]
      | right j =>
        simp only [raw,loaded,HandOff.pair,Fin.append_left,Fin.append_right]
        exact lane true j miss _ _

theorem load (b : ℕ) (s : Orientation) (C : Finset Contents.Cell) (x : Bits (one a)) :
    mask (wire a h) (cold a x) (packet a h b s C) = loaded a x C.card (clipped a b h s C) := by
  rw [exclusive]
  funext i
  by_cases e : i ∈ Set.range (wire a h)
  · obtain ⟨j,rfl⟩ := e
    rw [Cauchy.mask,fill_apply]
    rfl
  · rw [Cauchy.mask,fill_outside _ _ _ _ e,empty _ _ _ _ _ _ e,Bool.xor_false]

end Fourier.Staircase.Sweep.Mobile.MeetingEdge
