import Fourier.SingletonSeam

/-!
# Partial Fourier transform and the exact straight-cut action

The coordinates of a geometric singleton seam conjugate the actual
chronological computation to the matching-register transform. A left
multiplication translates pending images and acts by the increasing
rank permutation on the first tableau. The second tableau is unchanged.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid
open Edge Geometry Contents Young Strip

variable {s : Orientation} {m k N n i j : ℕ}
abbrev Total (s : Orientation) (n j : ℕ) := (grid s).rank j + (grid s).rest n j
abbrev Start (s : Orientation) (n : ℕ) := (grid s).Cut (initial n n) (cells n n)

def source (s : Orientation) (n : ℕ) : Start s n ≃ GroupN ((grid s).rank n) :=
  (tableEquiv rfl rfl n n).trans ((inputLabels s n).symm.trans (groupEquiv s n))

theorem source_wave (x : Start s n) :
    inputWave (signs s n) rfl x = Pi.single (source s n x) 1 := by
  obtain ⟨p,rfl⟩ := ((tableEquiv (g := grid s) rfl rfl n n).trans (inputLabels s n).symm).symm.surjective x
  let e := tableEquiv (g := grid s) rfl rfl n n
  have h : source s n (e.symm (permutationMatrix s p)) = groupEquiv s n p := by
    change groupEquiv s n ((inputLabels s n).symm (e (e.symm (inputLabels s n p)))) = _
    rw [Equiv.apply_symm_apply,Equiv.symm_apply_apply]
  erw [h]
  change inputWave (signs s n) rfl (e.symm (permutationMatrix s p)) = _
  rw [matrix_eq]
  exact input_on p

theorem at_source (f : GroupN ((grid s).rank n) → ℂ) :
    groupInput (signs s n) rfl (f ∘ source s n) = f := by
  funext p
  change (∑ x : Start s n, f (source s n x) * inputWave (signs s n) rfl x p) = _
  simp_rw [source_wave]
  rw [← Equiv.sum_comp (source s n).symm]
  simp [Pi.single_apply]

private theorem sweep_front (e : N = m+k) (v : GroupN (m+k) → ℂ) (l : Label N) :
    Young.Cut.sweepAt e (Young.Cut.front m k v) l =
      Young.fourier N (v ∘ Equiv.cast (congrArg GroupN e)) l := by
  subst N
  exact congrFun (Young.Cut.factorization v) l

private theorem sweep_injective (e : N = m+k) :
    Function.Injective (Young.Cut.sweepAt e) := by
  subst N
  exact Function.LeftInverse.injective (Young.Cut.reverse_suffix (n := m) (k := k))

def sourceAt (s : Orientation) (hj : j ≤ n) : Start s n ≃ GroupN (Total s n j) :=
  (source s n).trans (Equiv.cast (congrArg GroupN ((grid s).rank_rest hj)))

def partialTransform (s : Orientation) (hj : j ≤ n) (v : GroupN (Total s n j) → ℂ) :
    State s n j → ℂ :=
  through (signs s n) j hj (v ∘ sourceAt s hj)

variable (hj : j ≤ n)

theorem encoded_front (v : GroupN (Total s n j) → ℂ) :
    encoded (signs s n) hj (partialTransform s hj v) =
      Young.Cut.front ((grid s).rank j) ((grid s).rest n j) v := by
  let e := (grid s).rank_rest hj
  let f := v ∘ Equiv.cast (congrArg GroupN e)
  apply sweep_injective e
  funext l
  rw [partialTransform,sweep_through (signs s n) rfl hj,
    sweep_rectangle (signs s n) rfl,← fourier_rectangle (signs s n) rfl rfl,
    sweep_front]
  exact congrArg (fun w => Young.fourier _ w l) (at_source f)

theorem partial_at (v : GroupN (Total s n j) → ℂ) (X : State s n j) :
    partialTransform s hj v X =
      Young.Cut.front ((grid s).rank j) ((grid s).rest n j) v (mask hj X) (word X) := by
  rw [← encoded_front hj v,encoded_at]

def action (s : Orientation) (hj : j ≤ n) (p : GroupN (Total s n j))
    (v : State s n j → ℂ) (X : State s n j) : ℂ :=
  Young.Cut.action p (encoded (signs s n) hj v) (mask hj X) (word X)

theorem encoded_action (p : GroupN (Total s n j)) (v : State s n j → ℂ) :
    encoded (signs s n) hj (action s hj p v) =
      Young.Cut.action p (encoded (signs s n) hj v) := by
  funext a l
  obtain ⟨X,h⟩ := (coordinates s hj).surjective (a,l)
  have eq : mask hj X = a := congrArg Prod.fst h
  have eh : word X = l := congrArg Prod.snd h
  rw [← eq,← eh,encoded_at]
  rfl

theorem action_at (p : GroupN (Total s n j)) (v : State s n j → ℂ)
    (a : (grid s).Pending n j) (l : Label ((grid s).rank j)) :
    action s hj p v ((coordinates s hj).symm (Young.Cut.move p a,l)) =
      ∑ U : Tableau l.1, ((representation _).rep l.1 (Young.Cut.rank p a) l.2.1 U : ℂ) *
        v ((coordinates s hj).symm (a,⟨l.1,U,l.2.2⟩)) := by
  rw [← encoded_coordinates hj (action s hj p v) (Young.Cut.move p a) l,
    encoded_action, Young.Cut.action_at,Young.Cut.left]
  simp only [encoded_coordinates]

/-- The unitary is the actual segment of the public geometric schedule. -/
theorem action_intertwine (p : GroupN (Total s n j)) (v : GroupN (Total s n j) → ℂ) :
    action s hj p (partialTransform s hj v) =
      partialTransform s hj (fun a => v (p⁻¹ * a)) := by
  funext X
  rw [action,encoded_front,Young.Cut.intertwine,partial_at]

theorem action_cancel (p : GroupN (Total s n j)) (v : State s n j → ℂ) :
    Young.Cut.suffix _ _ (encoded (signs s n) hj (action s hj p v)) =
      Young.Cut.left p (Young.Cut.suffix _ _ (encoded (signs s n) hj v)) := by
  rw [encoded_action]
  have h := Young.Cut.cancel p
    (Young.Cut.suffix _ _ (encoded (signs s n) hj v))
  rw [Young.Cut.reverse_suffix] at h
  exact h


/-- The names of all unprocessed matching hits are visible as the
pending images of the deletion mask. -/
theorem marked_forward (X : State s n j) (u : {c // c ∈ remainingColumns n n j})
    (h : X.bits u = true) :
    image (Young.Cut.base (mask hj X)) u.val.2 = u.val.1 := by
  rcases u with ⟨⟨a,b⟩,mem⟩
  obtain ⟨p,_,hp⟩ := List.mem_flatMap.mp mem
  have hi : a < n := (mem_column.mp hp).1
  exact future_image hj X _ ((mask_at X hj).trans_ne one_ne_zero) hi
    (Or.inr ⟨mem,h⟩)

private theorem later_edge (hj : j ≤ i) (hi : i < n) :
    (seam n n j)[n+i]? = some (col i) := by
  rw [seam,List.getElem?_append_right (by simp [cols,rows];omega)]
  simp only [cols,rows,List.length_append,List.length_reverse,List.length_map,List.length_range,
    List.getElem?_map]
  have h : n+i-(j+n) < (List.range' j (n-j)).length := by simp;omega
  rw [List.getElem?_eq_getElem h]
  simp
  omega

theorem remaining_mem {c : RectangleSchedule.Cell} :
    c ∈ remainingColumns n n j ↔ c.1 < n ∧ j ≤ c.2 ∧ c.2 < n := by
  rw [remainingColumns,List.mem_flatMap]
  constructor
  · rintro ⟨t,ht,hc⟩
    obtain ⟨lo,rfl⟩ := mem_column.mp hc
    simp only [List.mem_range'_1] at ht
    omega
  · rintro ⟨lo,mid,hi⟩
    exact ⟨_,by simp only [List.mem_range'_1];omega,mem_column.mpr ⟨lo,rfl⟩⟩

theorem later_pending (X : State s n j) (lo : j ≤ i) (hi : i < n) :
    pending Prod.snd i X.bits = 1 := by
  have e := (X.link _ _ (later_edge lo hi)).2
  rw [seam_empty X rfl (n+i+1) (by omega),seam_empty X rfl (n+i) (by omega)] at e
  exact Nat.add_left_cancel e

theorem marked_mask (X : State s n j) (u : {c // c ∈ remainingColumns n n j}) :
    X.bits u = true ↔ image (Young.Cut.base (mask hj X)) u.val.2 = u.val.1 := by
  refine ⟨marked_forward hj X u,fun h => ?_⟩
  have hm := remaining_mem.mp u.property
  have nz : pending Prod.snd u.val.2 X.bits ≠ 0 :=
    (later_pending X hm.2.1 hm.2.2).trans_ne one_ne_zero
  obtain ⟨c,_,hc⟩ := Finset.exists_ne_zero_of_sum_ne_zero nz
  split at hc
  · rename_i e
    split at hc
    · rename_i he
      let v : {c // c ∈ remainingColumns n n j} := ⟨c,e⟩
      have fst := marked_forward hj X v he.2
      have snd : v.val.2 = u.val.2 := he.1
      rw [snd,h] at fst
      have eq : u = v := Subtype.ext (Prod.ext fst snd.symm)
      exact eq.symm ▸ he.2
    · contradiction
  · contradiction

theorem active_slot (X : State s n j) (hi : i < n) (u : Fin ((grid s).rank j)) :
    (Young.Cut.slot (mask hj X) u).val = i ↔
      (X.shape (n-i+j)).card ≤ u.val ∧ u.val < (X.shape (n-(i+1)+j)).card := by
  have row (a : ℕ) (ha : a < n) (lo : (X.shape (n-a+j)).card ≤ u.val)
      (up : u.val < (X.shape (n-(a+1)+j)).card) :
      (Young.Cut.slot (mask hj X) u).val = a := by
    have h := future_image hj X _ ((mask_at X hj).trans_ne one_ne_zero) ha
      (Or.inl ⟨lo,up⟩)
    exact (image_at (Young.Cut.base (mask hj X)) (u.castAdd _)).symm.trans h
  refine ⟨fun h => ?_,fun e => row _ hi e.1 e.2⟩
  have find (k : ℕ) (hu : u.val < (X.shape (n-k+j)).card) :
      ∃ a < k, (X.shape (n-a+j)).card ≤ u.val ∧ u.val < (X.shape (n-(a+1)+j)).card := by
    induction k with
    | zero =>
      rw [Nat.sub_zero,seam_empty X rfl (n+j) le_rfl] at hu
      exact (Nat.not_lt_zero _ hu).elim
    | succ k ih =>
      by_cases e : u.val < (X.shape (n-k+j)).card
      · obtain ⟨a,ha,he⟩ := ih e
        exact ⟨a,by omega,he⟩
      · exact ⟨k,by omega,le_of_not_gt e,hu⟩
  obtain ⟨a,ha,lo,up⟩ := find n (by rw [Nat.sub_self,Nat.zero_add,X.rank_eq];exact u.isLt)
  rw [h.symm.trans (row a ha lo up)]
  exact ⟨lo,up⟩

end Fourier.RectangleSchedule.UnitGrid
