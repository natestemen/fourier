import Fourier.StaircaseExchangeStyle

/-!
# One turn per block in each collection

The orientations depend only on the public side and block number
and on whether the current merge has reached that block. An appending
collection starts horizontal and ends vertical. A prepending collection
starts vertical and ends horizontal.
-/

namespace Fourier.Staircase.Exchange
open Secondary

def changeSide (p : Profile) (side : Bool) (cs : List ℕ) : Profile :=
  fun i => if i.1 = side ∧ i.2 ∈ cs then !p i else p i

def both (p : Profile) (cs : List ℕ) : Profile :=
  fun i => if i.2 ∈ cs then !p i else p i

def start : Profile := Prod.fst

variable {p : Profile} {f : Rule} {bs : List Bin} {d : Bool} {cs : List ℕ}

theorem done (p : Profile) (cs : List ℕ) (d : Bool) :
    changeSide (changeSide p d cs) (!d) cs = both p cs := by
  funext i
  cases he : i.1 <;> cases d <;> simp [changeSide,both,he]

theorem both_twice (p : Profile) (cs : List ℕ) : both (both p cs) cs = p := by
  funext i; by_cases h : i.2 ∈ cs <;> simp [both,h]

theorem changed (p : Profile) (d : Bool) {c : ℕ} (hc : c ∉ cs) :
    toggle (changeSide p d cs) (d,c) = changeSide p d (c::cs) := by
  funext i
  by_cases h : i = (d,c)
  · subst i; rw [toggle_at]; simp [changeSide,hc]
  · rw [toggle_off _ h]
    obtain ⟨a,b⟩ := i
    simp only [changeSide,List.mem_cons]
    by_cases eq : a = d
    · subst a
      have ne : b ≠ c := fun e => h (Prod.ext rfl e)
      simp [ne]
    · simp [eq]

theorem changed_nil (p : Profile) (d : Bool) : changeSide p d [] = p := by
  funext i; simp [changeSide]

theorem Uniform.rest {b : Bool} {c : ℕ} (h : Uniform p d (c::cs) b) :
    Uniform p d cs b := fun a ha => h a (List.mem_cons_of_mem _ ha)

theorem Uniform.turned {b : Bool} (h : Uniform p d cs b) :
    Uniform (changeSide p d cs) d cs (!b) := by
  intro c hc
  simp [changeSide,h c hc,hc]

theorem Uniform.fresh {b : Bool} {c : ℕ} (h : Uniform p d (c::cs) b) (hc : c ∉ cs) :
    Uniform (changeSide p d cs) d [c] b := by
  intro i hi
  obtain rfl := List.mem_singleton.mp hi
  simp [changeSide,hc,h _ List.mem_cons_self]

theorem Uniform.rev {b : Bool} (h : Uniform p d cs b) : Uniform p d cs.reverse b :=
  fun c hc => h c (List.mem_reverse.mp hc)

def incoming (d : Bool) (bs : List Bin) : List ℕ → List Step
  | [] => []
  | c :: cs => lift (row d c (keys bs)) (incoming d bs cs) ++
      loop (merge (groups d [c]) (groups d cs) bs) ++ [.turn (d,c)]

def outgoing (d : Bool) (bs : List Bin) : List ℕ → List Step
  | [] => []
  | c :: cs => outgoing d bs cs ++
      loop (merge (groups d cs.reverse) (groups d [c]) bs) ++ [.turn (d,c)]

theorem style_in (reg : Regular f bs) (nd : cs.Nodup) (initial : Uniform p d cs true) :
    Styled f p (incoming d bs cs) (changeSide p d cs) := by
  induction cs with
  | nil => rw [changed_nil]; exact .nil _
  | cons c cs ih =>
    obtain ⟨fresh,nd⟩ := List.nodup_cons.mp nd
    have a := (ih nd initial.rest).lift (row d c (keys bs))
    have b := styled_jobs (merge_agrees reg ((initial.fresh fresh).ready reg)
      (initial.rest.turned.ready reg))
    rw [incoming,← changed p d fresh]
    exact (a.append b).append (.turn (.nil _))

theorem style_out (reg : Regular f bs) (nd : cs.Nodup) (initial : Uniform p d cs false) :
    Styled f p (outgoing d bs cs) (changeSide p d cs) := by
  induction cs with
  | nil => rw [changed_nil]; exact .nil _
  | cons c cs ih =>
    obtain ⟨fresh,nd⟩ := List.nodup_cons.mp nd
    have a := ih nd initial.rest
    have b := styled_jobs (merge_agrees reg (initial.rest.turned.rev.ready reg)
      ((initial.fresh fresh).ready reg))
    rw [outgoing,← changed p d fresh]
    exact (a.append b).append (.turn (.nil _))

def first (d : Bool) (bs : List Bin) (cs : List ℕ) :=
  outgoing d bs cs.reverse ++ lift (atKeys (groups d cs) bs) (incoming (!d) bs cs)

theorem first_style (reg : Regular f bs) (nd : cs.Nodup) (a : Uniform p d cs false)
    (b : Uniform p (!d) cs true) : Styled f p (first d bs cs) (both p cs) := by
  have l := style_out reg ((List.reverse_perm cs).nodup_iff.mpr nd) a.rev
  rw [show changeSide p d cs.reverse = changeSide p d cs by funext i; simp [changeSide]] at l
  have ready : Uniform (changeSide p d cs) (!d) cs true := by
    intro i hi; simp [changeSide,b i hi]
  rw [first,← done p cs d]
  exact l.append ((style_in reg nd ready).lift _)

theorem forget_in (d : Bool) (bs : List Bin) (cs : List ℕ) :
    forget (incoming d bs cs) = prepend d bs cs := by
  induction cs with
  | nil => rfl
  | cons c cs ih =>
    rw [incoming,forget_append,forget_append,forget_lift,ih,forget_loop,
      show forget [.turn (d,c)] = [] by rfl,List.append_nil,prepend]

theorem forget_out (d : Bool) (bs : List Bin) (cs : List ℕ) :
    forget (outgoing d bs cs) = appendFrom d bs cs := by
  induction cs with
  | nil => rfl
  | cons c cs ih =>
    rw [outgoing,forget_append,forget_append,ih,forget_loop,
      show forget [.turn (d,c)] = [] by rfl,List.append_nil,appendFrom]

theorem forget_first (d : Bool) (bs : List Bin) (cs : List ℕ) :
    forget (first d bs cs) = collect d bs cs := by
  rw [first,forget_append,forget_lift,forget_in,forget_out,collect]

end Fourier.Staircase.Exchange
