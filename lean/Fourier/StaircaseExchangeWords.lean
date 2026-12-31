import Fourier.StaircaseExchangeBins
import Fourier.PrimaryExterior

/-!
# Actual lines and pieces on a saved branch

Every nonempty line uses exactly its own ceiling number of pieces. In
the secondary exchange (z = 0) the line is used whole. The order within
a run is unchanged by subdivision. No product decomposition of the
state between lines, bands or saved indices is assumed.
-/

noncomputable section
namespace Fourier.Staircase.Exchange
open Secondary Young Young.Cut.Panel Contents Strip Carrier.Circuit
open Primary (Chain)

variable {N v j : ℕ} {P : Plan N} {X : Type} {D : Action N X} {u : X → ℂ}

def splitLine (z n : ℕ) : List ℕ :=
  if z = 0 then (if n = 0 then [] else [n]) else Primary.pieces z n n

theorem split_signed {a n : ℕ} {d : Orientation}
    (h : SignedAt D a n d u) (z : ℕ) : Chain D d u a (splitLine z n) (a+n) := by
  rw [splitLine]
  split
  · split
    next e => subst n; exact .nil _
    · exact .cons h (.nil _)
  next pos => exact Primary.piece_chain h (Nat.pos_of_ne_zero pos) le_rfl

theorem split_short {z n k : ℕ} (pos : 0 < z) (h : k ∈ splitLine z n) : k ≤ z := by
  rw [splitLine,if_neg pos.ne'] at h
  exact Primary.pieces_small h

def cap (v : ℕ) (x : Slot) (b : Bool) :=
  if b then Reading.V v x.band else Reading.H x.band

variable (A : Shapes P v j)

def realLine (x : Slot) (b : Bool) (i : ℕ) :=
  if h : x.chunk < j then
    Reading.length (Seeds.orient b) (Reading.block (A x.side ⟨x.chunk,h⟩) x.band) i
  else 0

def band (z : ℕ) (b : Bool) (x : Slot) :=
  (List.range (cap v x b)).flatMap fun i => splitLine z (realLine A x b i)

def word (z : ℕ) (b : Bool) (xs : List Slot) := xs.flatMap (band A z b)

variable {A} {z : ℕ} {b : Bool} {xs ys p r : List Slot} {x : Slot}

theorem word_short {k : ℕ} (pos : 0 < z) (h : k ∈ word A z b xs) : k ≤ z := by
  obtain ⟨_,_,hh⟩ := List.mem_flatMap.mp h
  obtain ⟨_,_,hl⟩ := List.mem_flatMap.mp hh
  exact split_short pos hl

theorem lines_cover (A : Shapes P v j) (x : Slot) (b : Bool) (hx : x.chunk < j) :
    Reading.offset (Seeds.orient b) (Reading.block (A x.side ⟨x.chunk,hx⟩) x.band)
      (cap v x b) = volume A x := by
  rw [volume,dif_pos hx]
  apply congrArg Finset.card
  apply Finset.filter_true_of_mem
  intro a ha
  have e := Reading.inside_block (A x.side ⟨x.chunk,hx⟩) (w := v) (min_le_left _ _) ha
  cases b
  · exact e.1
  · exact e.2

theorem band_signed (fit : P.a + width (volume A) xs ≤ N) (mem : x ∈ xs)
    (seed : Chunks.AtSeed D A xs x b u) (z : ℕ) :
    let a := start (volume A) x P.a xs
    Chain D (Seeds.orient b) u a (band A z b x) (a+volume A x) := by
  obtain ⟨i,l,μ,rfl,eq,prep⟩ := seed
  let x := Chunks.tag i l
  let a := start (volume A) x P.a xs
  unfold carriers at prep
  rw [embed_mem mem fit] at prep
  have partial' (k : ℕ) : Chain D (Seeds.orient b) u a
      ((List.range k).flatMap fun r => splitLine z (realLine A x b r))
      (a+Reading.offset (Seeds.orient b) μ.val k) := by
    induction k with
    | zero => simp [Reading.offset]; exact .nil _
    | succ k ih =>
      rw [List.range_succ,List.flatMap_append,List.flatMap_cons,List.flatMap_nil,
        List.append_nil,Reading.offset_next,← Nat.add_assoc]
      refine ih.append ?_
      have he : realLine A x b k = Reading.length (Seeds.orient b) μ.val k := by
        rw [realLine,dif_pos (show x.chunk < j from i.2.isLt),eq]; rfl
      rw [he]
      exact split_signed (prep.line (D := D) k) z
  have h := partial' (cap v x b)
  have he : Reading.offset (Seeds.orient b) μ.val (cap v x b) = volume A x := by
    rw [eq]; exact lines_cover A x b i.2.isLt
  rw [he] at h
  exact h

/-- Combine consecutive signed slots using the current physical offsets. -/
theorem word_signed (nd : (p ++ xs ++ r).Nodup)
    (fit : P.a + width (volume A) (p ++ xs ++ r) ≤ N)
    (ready : ∀ x ∈ xs, Chunks.AtSeed D A (p ++ xs ++ r) x b u) (z : ℕ) :
    let a := P.a + width (volume A) p
    Chain D (Seeds.orient b) u a (word A z b xs) (a+width (volume A) xs) := by
  induction xs generalizing p with
  | nil => exact .nil _
  | cons x xs ih =>
    have loc : Loc (volume A) x 0 P.a (p ++ (x::xs) ++ r) (P.a + width (volume A) p) := by
      rw [List.append_assoc,loc_append]; right; left; exact ⟨rfl,rfl⟩
    have hh := band_signed fit loc.mem (ready x List.mem_cons_self) z
    dsimp only at hh ⊢
    rw [start_eq loc nd] at hh
    have he : p ++ [x] ++ xs ++ r = p ++ (x::xs) ++ r := by simp
    have tail := ih (p := p ++ [x]) (by rwa [he]) (by rwa [he])
      (by rw [he]; exact fun i hi => ready i (List.mem_cons_of_mem _ hi))
    dsimp only at tail
    rw [width_append,width_cons,width_nil,Nat.add_zero,← Nat.add_assoc] at tail
    rw [width_cons,← Nat.add_assoc]
    exact hh.append tail

end Fourier.Staircase.Exchange
